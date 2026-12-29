"""T015: compare nine arms in successive rest-to-rest slews with the inertia of Wie 2002.

Units: rad, s, kg m², N m, N m s. Radii and margins are normalized by h0=1.
Assumptions: no disturbance and no gimbal acceleration limit; the state is not projected on the line at a return.
The attitude frame of the next slew is moved to the previous target. The actual residual attitude error,
omega, delta, and the absolute time with the tail are kept. The total time is sum(T_settle).
--quick is a prefix of the full random sample; --full runs only when given explicitly.
"""

import argparse
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.dont_write_bytecode = True

import numpy as np
from scipy.spatial.transform import Rotation

import cmg_pyramid as cmg
import rate_limited_time as rlt
import robust_closed_loop as rcl
import t010_single_maneuver_check as t010
import t011_sequence_check as t011
import t012_sequence_return_check as t012
import t013_time_histories as t013

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "20261211_t016_"
PROFILE_MODES = ("robust", "center", "window")
PROFILE_WINDOW_ATOL = 1e-12
BETA_STAR_RAD = t010.BETA_STAR_RAD
J_WIE = np.array([[21400., 2100., 1800.], [2100., 20100., 500.], [1800., 500., 5000.]])
H0_WIE = 1000.0  # N m s
GIMBAL_RATE_LIMIT = 1.0  # rad/s
TAU_LIMIT = 1000.0  # N m
OMEGA_LIMIT_DEG = 10.0
OMEGA_LIMIT = np.deg2rad(OMEGA_LIMIT_DEG)
R_A = 1.8894  # h0; fixed uniform radius, not optimized again.
SEED = 20261210
N_MC, N_MANEUVERS = 100, 10
QUICK_MC, QUICK_MANEUVERS = 2, 3
ANGLE_RANGE_DEG = (30.0, 90.0)
INERTIA_SCALE_RANGE = (0.9, 1.1)
INERTIA_ROTATION_MAX_DEG = 3.0
ENVELOPE_STARTS = 200
GSR_PHASES = np.array([0.0, np.pi/2.0, np.pi])
GSR_EPSILON = 0.01
GSR_FREQUENCY = 0.5*np.pi  # rad/s
TORQUE_ZERO_TOL = 1e-6*TAU_LIMIT  # N m, fixed before the run
ARMS = ("M", "M_max", "A", "B", "C", "CR", "B_eq", "C_eq", "CR_eq")
PLOT_ARMS = ("M", "A", "B", "C", "CR")
CONSTRAINED = ("M", "M_max", "A")
PREDICTED_TIME_TIE_S = 1e-9
SETTLING_BANDS_DEG = (rcl.SETTLING_ERROR_DEG, 0.05, 0.2)
NULL_ARMS = ("B", "B_eq")
GSR_ARMS = ("C", "CR", "C_eq", "CR_eq")
GUO_GAMMAS_DEG = t010.GUO_GAMMAS_DEG
GRID_FILE = ROOT / "results/data/20261129_v8_sphere_null.npz"
FIGURE_DPI = 160
PLOT_ERROR_FLOOR_DEG = 1e-8  # Limits only the display in log plots; metrics and settling tolerances are unchanged.


@contextmanager
def wie_context():
    """Replace the rcl constants imported by name and the original rlt constants together, and restore them exactly."""
    changes = ((rcl, "J0", J_WIE), (rlt, "J", J_WIE)) + tuple(
        (module, name, value) for module in (rcl, rlt) for name, value in
        (("H0", H0_WIE), ("GIMBAL_RATE_MAX", GIMBAL_RATE_LIMIT), ("TAU_MAX", TAU_LIMIT)))
    previous = [(module, name, getattr(module, name)) for module, name, _ in changes]
    try:
        for module, name, value in changes:
            setattr(module, name, value.copy() if isinstance(value, np.ndarray) else value)
        with t010.beta_context(BETA_STAR_RAD):
            yield
    finally:
        for module, name, value in previous:
            setattr(module, name, value)


@contextmanager
def timestep_context(dt):
    """Apply the maximum step of the CLI convergence check and restore everything on normal or exceptional exit."""
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive.")
    previous = rcl.DT
    try:
        rcl.DT = float(dt)
        yield
    finally:
        rcl.DT = previous


def unit(vector):
    """Normalize a finite 3-vector."""
    vector = np.asarray(vector, float)
    norm = np.linalg.norm(vector)
    if vector.shape != (3,) or not np.isfinite(norm) or norm == 0.0:
        raise ValueError("Expected a finite nonzero direction (3,).")
    return vector/norm


def sample_inertia(rng):
    """Return (J_true [kg m²], s [1], rotation angle [rad]). The axis is a normalized normal sample."""
    eigenvalues, vectors = np.linalg.eigh(J_WIE)
    scales = rng.uniform(*INERTIA_SCALE_RANGE, size=3)
    axis = unit(rng.standard_normal(3))
    angle = rng.uniform(0.0, np.deg2rad(INERTIA_ROTATION_MAX_DEG))
    rotated = Rotation.from_rotvec(angle*axis).as_matrix() @ vectors
    return (rotated*(eigenvalues*scales)) @ rotated.T, scales, float(angle)


@dataclass
class Sequence:
    scenario: str
    sequence_id: int
    axes: np.ndarray
    angles: np.ndarray
    inertia: np.ndarray
    inertia_scales: np.ndarray
    inertia_rotation: float
    inertia_redraws: int = 0


def make_scenarios(quick=False, sequences=None):
    """Sample all inputs first and then take the quick prefix, so that both modes have the same inputs."""
    rng = np.random.default_rng(SEED)
    axes = rng.standard_normal((N_MC+1, N_MANEUVERS, 3))
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    angles = np.deg2rad(rng.uniform(*ANGLE_RANGE_DEG, size=(N_MC+1, N_MANEUVERS)))
    samples = [(J_WIE.copy(), np.ones(3), 0.0)] + [sample_inertia(rng) for _ in range(N_MC)]
    redraws = np.zeros(N_MC+1, dtype=int)
    # After the main random stream is used up, only sequences violating the triangle inequality are redrawn from a separate stream.
    for i in range(1, N_MC+1):
        retry_rng = np.random.default_rng([SEED, i])
        moments = np.linalg.eigvalsh(samples[i][0])
        while moments[0]+moments[1] <= moments[2]:
            samples[i] = sample_inertia(retry_rng)
            redraws[i] += 1
            moments = np.linalg.eigvalsh(samples[i][0])
    count, length = (QUICK_MC+1, QUICK_MANEUVERS) if quick else (N_MC+1, N_MANEUVERS)
    indices = range(count) if sequences is None else sorted(set(sequences))
    if sequences is not None and (not indices or any(i < 1 or i > N_MC for i in indices)):
        raise ValueError(f"sequences must contain Monte Carlo IDs in 1..{N_MC}.")
    return [Sequence("representative" if i == 0 else "monte_carlo", i,
                     axes[i, :length].copy(), angles[i, :length].copy(), *samples[i], int(redraws[i]))
            for i in indices]


def gsr_action(a, vector, damping, epsilon):
    """Return A# c (before the closed-loop sign). epsilon is ordered as (epsilon1,2,3)."""
    a, vector, epsilon = np.asarray(a), np.asarray(vector), np.asarray(epsilon)
    shape = np.broadcast_shapes(a.shape[:-2], vector.shape[:-1], epsilon.shape[:-1],
                                np.shape(damping))
    e = np.broadcast_to(np.eye(3), shape+(3, 3)).copy()
    for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        e[..., i, j] = e[..., j, i] = epsilon[..., k]
    transpose = a.swapaxes(-1, -2)
    dual = np.linalg.solve(a @ transpose + np.asarray(damping)[..., None, None]*e,
                           vector[..., None])
    return (transpose @ dual)[..., 0]


def gsr_rhs(state, times, reference, axes, inertias, inverses, with_disturbance=False,
            epsilon=None):
    """Copy of the MP branch of rcl.closed_loop_rhs: the only steering difference is E in place of I."""
    q, omega, delta = state[:, :4], state[:, 4:7], state[:, 7:]
    q_ref = rcl.rotation_quaternion(axes, reference[:, 0])
    error = rcl.quaternion_error(q_ref, q)
    omega_ref = rcl.rotate_to_body(error, axes*reference[:, 1, None])
    alpha_ref = rcl.rotate_to_body(error, axes*reference[:, 2, None])
    a, h = cmg.jacobian(delta), rcl.H0*cmg.H(delta)
    signed_vector = error[:, 1:]*np.where(error[:, :1] >= 0.0, 1.0, -1.0)
    command = (-2.0*rcl.WN**2*(signed_vector @ rcl.J0.T)
               - 2.0*rcl.XI*rcl.WN*((omega-omega_ref) @ rcl.J0.T)
               + alpha_ref @ rcl.J0.T + np.cross(omega, omega @ rcl.J0.T+h))
    gram = a @ a.swapaxes(-1, -2)
    damping = rcl.LAMBDA0*np.exp(-rcl.MU*np.maximum(np.linalg.det(gram), 0.0))
    if epsilon is None:
        epsilon = GSR_EPSILON*np.sin(GSR_FREQUENCY*np.asarray(times)[:, None]+GSR_PHASES)
    rates = -gsr_action(a, command/rcl.H0, damping, epsilon)
    demand = np.max(np.abs(rates), axis=-1)
    rates *= np.minimum(1.0, rcl.GIMBAL_RATE_MAX/np.maximum(demand, np.finfo(float).tiny))[:, None]
    external = rcl.disturbance(times) if with_disturbance else np.zeros((len(state), 3))
    derivative = rcl.dynamics(state, inertias, inverses, rates, a, h, external)
    actual = -rcl.H0*(a @ rates[..., None])[..., 0]
    diagnostics = np.column_stack((np.sqrt(np.maximum(np.linalg.eigvalsh(gram)[:, 0], 0.0)),
                                   np.linalg.norm(actual-command, axis=-1),
                                   np.max(np.abs(rates), axis=-1), demand > rcl.GIMBAL_RATE_MAX,
                                   np.linalg.norm(h, axis=-1)/rcl.H0, rcl.quaternion_angle(error)))
    return derivative, diagnostics


@lru_cache(maxsize=1)
def envelope_module():
    """Load the envelope module read-only. Its change of the import path is undone."""
    spec = importlib.util.spec_from_file_location("t015_envelope_source",
        ROOT / "code/checks/20261210_envelope_gap.py")
    module = importlib.util.module_from_spec(spec)
    previous = sys.path.copy()
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = previous
    return module


def envelope_reach(direction, beta_rad=BETA_STAR_RAD):
    """Envelope in one direction from 200 starts with a fixed seed. Other beta values support only the analytic z axis."""
    d = unit(direction)
    if d[0] == 0.0 and d[1] == 0.0:
        radius = float(4.0*np.sin(beta_rad))
        return radius, radius, "hull"
    if beta_rad != BETA_STAR_RAD:
        raise ValueError("Only the analytic z-axis envelope is generalized to other beta values.")
    source = envelope_module()
    rho, normal = source.hull_radius(d)
    point, nmin = source.support_point(normal)
    if nmin > 1e-6 and np.linalg.norm(point-rho*d) < source.ON_RAY_TOL:
        return float(rho), float(rho), "hull"
    digest = hashlib.sha256(np.asarray(d, dtype="<f8").tobytes()).digest()
    rng = np.random.default_rng(np.random.SeedSequence([SEED, *np.frombuffer(digest, dtype="<u4")]))
    starts = [source.delta_from_support(normal), *rng.uniform(-np.pi, np.pi, (ENVELOPE_STARTS-1, 4))]
    radius = float(source.reach_slsqp(d, starts))
    if not np.isfinite(radius) or not 0.0 < radius <= rho+source.ON_RAY_TOL:
        raise ValueError(f"Invalid envelope reach: {radius}, hull={rho}, direction={d.tolist()}")
    return radius, float(rho), "dimple"


@dataclass
class PairRadii:
    gammas: np.ndarray
    rays: np.ndarray
    radii: np.ndarray
    exceptions: list

    @property
    def minima(self):
        return np.min(self.radii, axis=1)

    @property
    def best(self):
        if self.exceptions:
            raise ValueError("A nearest-pair cone contains exceptional rays; see exception_rays.")
        return int(np.argmax(self.minima))


def m_pair_radii(direction):
    """Compute the 2 x 19 closed-form margin radii of the nearest pair and record every exceptional ray."""
    d = unit(direction)
    gammas = np.deg2rad(rcl.MODE_PAIR_GAMMAS_DEG[int(rcl.nearest_axis_pair(d))])
    rays = rcl.cone_directions(d, rcl.PSI_DEG)
    radii, exceptions = np.full((2, len(rays)), np.nan), []
    for member, gamma in enumerate(gammas):
        for index, ray in enumerate(rays):
            try:
                value = t013.closed_form_radii(t013.member_direction(ray, gamma))[1]
                if not np.isfinite(value) or value <= 0.0:
                    raise ValueError(f"Invalid closed-form radius: {value}")
                radii[member, index] = value
            except Exception as error:
                exceptions.append(dict(source="M", gamma_deg=float(np.rad2deg(gamma)),
                    ray_index=index, direction=ray.tolist(), error=f"{type(error).__name__}: {error}"))
    return PairRadii(gammas, rays, radii, exceptions)


def load_null_grid():
    """Read the data in the verified Guo order (-180,-120,-60,0,60,120 deg)."""
    with np.load(GRID_FILE) as archive:
        grid, radii = archive["grid"].copy(), archive["r"].copy()
    if grid.shape != (40000, 3) or radii.shape != (6, 40000):
        raise ValueError("Unexpected v8 null-grid shape.")
    return grid, radii


def b_cone_radii(direction, grid, radii):
    """Return the grid index with the largest dot product for each of the 19 rays and the minimum per candidate."""
    rays = rcl.cone_directions(unit(direction), rcl.PSI_DEG)
    indices = np.argmax(grid @ rays.T, axis=0)
    minima = np.min(radii[:, indices], axis=1)
    if not np.all(np.isfinite(minima)) or np.any(minima <= 0.0):
        raise ValueError("Nonpositive or nonfinite v8 cone radius.")
    return minima, indices


def planning_cap(axis, radius):
    """Apply the same body-rate limit to all arms with the nominal inertia [h0]."""
    rate_cap = OMEGA_LIMIT*np.linalg.norm(J_WIE @ unit(axis))/H0_WIE
    return float(min(rcl.KAPPA*radius, rate_cap)), bool(rate_cap <= rcl.KAPPA*radius)


def family_segments(delta, gamma):
    """Move only the family coordinate and keep the residual of the actual delta (T011)."""
    travel = float(cmg.wrap(gamma-t011.family_projection(delta)[0]))
    if abs(travel) <= rcl.MEMBER_GAMMA_ATOL:
        return []
    return t012.signed_segment(rcl.CONSTRAINT_E, travel)


def reconfiguration_segments(arm, delta, gamma, first=False):
    """Reuse only the straight-line segment function of T012 N-TR. The HIT map is not used."""
    if arm in NULL_ARMS and gamma is None:
        return []
    if arm in ("C", "C_eq") or (arm in ("CR", "CR_eq") and first):
        return []
    if arm in CONSTRAINED:
        return family_segments(delta, gamma)
    if t011.family_projection(delta)[1] > t011.FAMILY_TOL:
        return t012.return_segments(delta, gamma)
    return family_segments(delta, gamma)


def predicted_time(arm, delta, gamma, radii, rdot_max, inertia, theta, cap, first=False):
    """Common objective of the candidates [s]: actual return/reconfiguration segments + nominal reference duration.

    The Reference and segments used in the selection are returned too, so they are not computed again.
    """
    reference = rcl.plan_reference(radii, rdot_max, inertia, theta, cap)
    segments = reconfiguration_segments(arm, delta, gamma, first)
    return float(sum(t for _, t in segments)+reference.duration), reference, segments


def profile_rates(trace, profile="robust"):
    """Apply the same magnitude window/ray minimum to all candidates [h0/s]."""
    if profile not in PROFILE_MODES:
        raise ValueError(f"Unknown profile: {profile}")
    if profile == "center":
        return trace.rdot_max[0].copy()
    rates = trace.rdot_max if profile == "robust" else trace.rdot_max[:1]
    reaches = np.asarray(trace.r_reach).reshape(-1)[:len(rates)]
    # Zeros after r_reach are not candidates. The minima over rays and over the window can be exchanged.
    valid = np.where(trace.radii[None, :] <= reaches[:, None], rates, np.inf)
    stops = np.searchsorted(trace.radii, trace.radii/rcl.KAPPA+PROFILE_WINDOW_ATOL, side="right")
    result = np.array([np.min(valid[:, i:stop]) for i, stop in enumerate(stops)])
    result[result == np.inf] = 0.0
    return result


def profile_diagnostics(trace, rates, cap, profile):
    """Window excess [h0] and smallest rate ratio to the center [1] of the selected candidate."""
    reaches = np.asarray(trace.r_reach).reshape(-1)
    if profile != "robust":
        reaches = reaches[:1]
    overshoot = float(np.max(np.maximum(0.0, cap/rcl.KAPPA-reaches)))
    if profile == "center":
        return overshoot, 1.0
    mask = trace.radii <= cap
    center = trace.rdot_max[0, mask]
    # Assumption: if a point with zero center rate lies inside the cap, the 0/0 ratio is undefined and left as NaN.
    ratio = float(np.min(rates[mask]/center)) if np.all(center > 0.0) else np.nan
    return overshoot, ratio


@dataclass
class Selection:
    plan: rcl.Plan | None
    segments: list
    plan_time_s: float
    rate_limited: bool = False
    a_cap_exceeds_cone: bool = False
    exceptions: tuple = ()
    error: str = ""
    candidate: int | None = None
    predicted_time_s: float = np.nan
    member_is_larger: bool | None = None
    radius_over_best: float | None = None
    option: str = ""
    profile_mode: str = "robust"
    profile_window_overshoot: float | None = None
    profile_min_ratio: float | None = None


class Planner:
    """Cache of common calculations per slew. The measured time of shared calculations is counted in each dependent arm."""

    def __init__(self, axis, theta, grid, profile="robust"):
        if profile not in PROFILE_MODES:
            raise ValueError(f"Unknown profile: {profile}")
        self.profile_mode = profile
        self.axis, self.theta, self.grid = unit(axis), float(theta), grid
        momentum = -J_WIE @ self.axis
        self.inertia = float(np.linalg.norm(momentum))
        self.direction = momentum/self.inertia
        self.cache = {}

    def measured(self, key, function):
        if key not in self.cache:
            started = time.perf_counter()
            try:
                result, error = function(), None
            except Exception as exc:
                result, error = None, f"{type(exc).__name__}: {exc}"
            self.cache[key] = result, time.perf_counter()-started, error
        return self.cache[key]

    def envelope_cone(self):
        radii, errors = [], []
        for index, ray in enumerate(rcl.cone_directions(self.direction, rcl.PSI_DEG)):
            try:
                radii.append(envelope_reach(ray)[0])
            except Exception as error:
                radii.append(np.nan)
                errors.append(dict(source="envelope", ray_index=index,
                                   direction=ray.tolist(), error=f"{type(error).__name__}: {error}"))
        return float(np.min(radii)), errors

    def profile(self, law, gamma):
        rays = (rcl.cone_directions(self.direction, rcl.PSI_DEG) if self.profile_mode == "robust"
                else self.direction[None])
        return rcl.trace_paths(rcl.family(gamma)[None], rays,
            store_rates=True, steering=law, null_gain=1.0 if law == "mp" else 0.0,
            parameter_box=law == "constrained")

    def stay_profile(self, delta):
        """The stay radius is as in T012 N-TR; only the rays of rdot follow the profile mode."""
        radius = float(rcl.robust_reach(delta, self.direction, null_gain=t011.GRADIENT_GAIN))
        rays = (rcl.cone_directions(self.direction, rcl.PSI_DEG) if self.profile_mode == "robust"
                else self.direction[None])
        profile = rcl.trace_paths(np.asarray(delta)[None], rays,
                                 store_rates=True, null_gain=t011.GRADIENT_GAIN)
        return radius, profile

    def select(self, arm, delta, first=False, m_selection=None):
        elapsed, errors, exceeds, candidate = 0.0, [], False, None
        lookup_wall = 0.0
        charged = set()
        larger, radius_ratio = None, None
        overshoot, min_ratio = None, None
        option_name = ""

        def get(key, function):
            nonlocal elapsed, lookup_wall
            lookup_start = time.perf_counter()
            result, duration, error = self.measured(key, function)
            lookup_wall += time.perf_counter()-lookup_start
            if key not in charged:
                elapsed += duration
                charged.add(key)
            if error is not None:
                raise ValueError(error)
            return result

        started = time.perf_counter()
        try:
            # Count the actual time of a shared calculation once for each dependent arm.
            if arm in CONSTRAINED:
                pair = get("pair", lambda: m_pair_radii(self.direction))
                errors.extend(pair.exceptions)
                largest = pair.best
                gammas, minima = pair.gammas, pair.minima
                eligible = np.arange(len(gammas))
                if arm == "A":
                    eligible = np.flatnonzero(minima >= R_A)
                    if not len(eligible):
                        exceeds = True
                        eligible = np.array([largest])
            elif arm in NULL_ARMS:
                minima, _ = get("null", lambda: b_cone_radii(self.direction, *self.grid))
                stay_radius, stay_profile = get(("stay", tuple(delta)), lambda: self.stay_profile(delta))
                minima = np.r_[minima, stay_radius]
                largest = int(np.argmax(minima))
                # Keep the Guo numbers 0--5. stay has no selected gamma.
                gammas = [*np.deg2rad(GUO_GAMMAS_DEG), None]
                eligible = np.arange(len(gammas))
            else:
                radius, exceptions = get("envelope", self.envelope_cone)
                errors.extend(exceptions)
                if errors:
                    raise ValueError("Envelope cone contains exceptional rays; see exception_rays.")
                gamma = 0.0
            if arm in ("M", "A", *NULL_ARMS):
                options = []
                law = "constrained" if arm in CONSTRAINED else "mp"
                for index in eligible:
                    gamma = gammas[index]
                    radius = R_A if arm == "A" else float(minima[index])
                    cap, rate_limited = planning_cap(self.axis, radius)
                    profile = (stay_profile if gamma is None else
                               get((law, gamma), lambda: self.profile(law, gamma)))
                    rate_key = ("rdot", law, gamma if gamma is not None else tuple(delta))
                    rates = get(rate_key, lambda: profile_rates(profile, self.profile_mode))
                    prediction, reference, segments = predicted_time(arm, delta, gamma,
                        profile.radii, rates, self.inertia, self.theta, cap, first)
                    options.append((prediction, radius, int(index), reference, segments, cap, rate_limited,
                                    profile, rates))
                shortest = min(option[0] for option in options)
                # Among candidates within 1 ns of the minimum, take the larger planning radius; exact ties keep the original order.
                prediction, radius, best, reference, segments, cap, rate_limited, profile, rates = max(
                    (option for option in options if option[0] <= shortest+PREDICTED_TIME_TIE_S),
                    key=lambda option: option[1])
                gamma = gammas[best]
            else:
                # M_max keeps the largest-radius rule of v2 and does not select by predicted_time.
                if arm == "M_max":
                    best = largest
                    gamma, radius = float(gammas[best]), float(minima[best])
                cap, rate_limited = planning_cap(self.axis, radius)
                if arm in GSR_ARMS:
                    radii = np.linspace(0.0, rcl.R_MAX, int(round(rcl.R_MAX/rcl.DR))+1)
                    rates = np.full_like(radii, rcl.TAU_MAX/rcl.H0)
                else:
                    profile = get(("constrained", gamma), lambda: self.profile("constrained", gamma))
                    radii = profile.radii
                    rates = get(("rdot", "constrained", gamma),
                                lambda: profile_rates(profile, self.profile_mode))
                reference = rcl.plan_reference(radii, rates, self.inertia, self.theta, cap)
                segments = reconfiguration_segments(arm, delta, gamma, first)
                prediction = float(sum(t for _, t in segments)+reference.duration)
            if arm not in GSR_ARMS:
                larger = bool(minima[best] == minima[largest])
                radius_ratio = float(radius/minima[largest])
                if arm in NULL_ARMS:
                    candidate = best if gamma is not None else None
                    option_name = ("stay" if gamma is None else
                        "return_gamma" if t011.family_projection(delta)[1] > t011.FAMILY_TOL else "gamma")
            if arm.endswith("_eq"):
                if m_selection is None or m_selection.plan is None:
                    if m_selection is not None:
                        errors.extend(m_selection.exceptions)
                    raise ValueError("M reference unavailable.")
                reference = m_selection.plan.reference
                cap, rate_limited = m_selection.plan.r_cap, m_selection.rate_limited
                radius = m_selection.plan.raw_cap
                elapsed += m_selection.plan_time_s
                if arm != "B_eq":
                    prediction = float(sum(t for _, t in segments)+reference.duration)
            if arm not in GSR_ARMS:
                # B_eq is also evaluated with the flown cap of the CSV; its rays/profile are those of the selected B candidate.
                overshoot, min_ratio = profile_diagnostics(profile, rates, cap, self.profile_mode)
            travel = sum(t for _, t in segments)
            plan = rcl.Plan(0, self.axis, self.theta, arm, gamma, radius, radius, cap,
                            travel, reference, "random", 1.0)
            return Selection(plan, segments, elapsed+time.perf_counter()-started-lookup_wall,
                             rate_limited, exceeds, tuple(errors), candidate=candidate,
                             predicted_time_s=prediction, member_is_larger=larger,
                             radius_over_best=radius_ratio, option=option_name,
                             profile_mode=self.profile_mode, profile_window_overshoot=overshoot,
                             profile_min_ratio=min_ratio)
        except Exception as error:
            # Failures are kept as rows. Arms that can continue are not stopped.
            return Selection(None, [], elapsed+time.perf_counter()-started-lookup_wall,
                             a_cap_exceeds_cone=exceeds, exceptions=tuple(errors),
                             error=f"{type(error).__name__}: {error}",
                             candidate=candidate, profile_mode=self.profile_mode)


def momentum_residual(state, inertias):
    """Magnitude of the total momentum of accepted integration states [h0]; RK predictors are not stored states."""
    momentum = (inertias @ state[:, 4:7, None])[..., 0] + rcl.H0*cmg.H(state[:, 7:])
    return np.linalg.norm(momentum, axis=-1)/rcl.H0


class BatchRecorder:
    """Connect the existing settling/diagnostic definitions to the nine arms. RK4 steps are split at the switch times."""

    def __init__(self, selections, arms, inertias, offsets, record):
        self.selections, self.arms = selections, np.asarray(arms)
        self.inertias, self.inverses = inertias, np.linalg.inv(inertias)
        self.offsets, self.record = offsets, np.asarray(record)
        self.stops = np.array([s.plan.reference.duration+rcl.SETTLING_TAIL for s in selections])
        self.targets = rcl.rotation_quaternion(np.array([s.plan.axis for s in selections]),
                                               np.array([s.plan.theta for s in selections]))
        n = len(arms)
        self.integral = np.zeros(n)
        self.peak_rate_demand = np.zeros(n)
        self.max_torque_error_unsat = np.full(n, np.nan)
        self.min_sigma_c = np.full(n, np.inf)
        self.reconf_min_sigma = np.full(n, np.inf)
        self.reconf_error = np.full(n, np.nan)
        self.residual = np.zeros(n)
        self.history = [[] for _ in arms]
        self.step_index, self.stage, self.final = 0, 0, False
        self.step = np.zeros(n)
        self.active = np.zeros(n, bool)
        self.original_rhs, self.original_reconfigure = rcl.closed_loop_rhs, rcl.reconfigure

    def save_sample(self, state, times, metrics, active, reconfiguration=False):
        for i in np.flatnonzero(self.record & active):
            self.history[i].append(dict(t=float(times[i]),
                error_deg=float(np.rad2deg(rcl.quaternion_angle(
                    state[i, :4] if reconfiguration else rcl.quaternion_error(self.targets[i], state[i, :4])))),
                momentum=float(np.linalg.norm(cmg.H(state[i, 7:]))),
                cap=np.nan if reconfiguration else self.selections[i].plan.r_cap,
                torque_error=np.nan if reconfiguration else float(metrics[i, 1]),
                sigma=float(np.linalg.svd(cmg.jacobian(state[i, 7:]), compute_uv=False)[-1]),
                sigma_c=(np.nan if self.arms[i] not in CONSTRAINED else
                         float(rcl.constrained_margin(cmg.jacobian(state[i, 7:]) @ rcl.CONSTRAINT_T))),
                reconfiguration=reconfiguration))

    def reconfigure(self, gammas, inertias, with_disturbance=True, **kwargs):
        """Observe the dynamics calls of the segment RK4. The original return integration and states are used unchanged."""
        segments = kwargs["reconfiguration_segments"]
        n, schedule = len(segments), []
        elapsed = np.zeros(n)
        for j in range(max((len(s) for s in segments), default=0)):
            duration = np.array([s[j][1] if j < len(s) else 0.0 for s in segments])
            for k in range(int(np.ceil(np.max(duration)/rcl.DT))):
                local = np.minimum(k*rcl.DT, duration)
                step = np.minimum(rcl.DT, np.maximum(duration-local, 0.0))
                schedule.append((self.offsets+elapsed+local, step))
            elapsed += duration
        original_dynamics, calls = rcl.dynamics, 0

        def observe(state, matrices, inverses, rates, a, h, external):
            nonlocal calls
            times, step = schedule[calls//4]
            stage, active = calls % 4, step > 0.0
            sigma = np.linalg.svd(a, compute_uv=False)[:, -1]
            self.reconf_min_sigma[active] = np.minimum(self.reconf_min_sigma[active], sigma[active])
            error = np.rad2deg(rcl.quaternion_angle(state[:, :4]))
            self.reconf_error[active] = np.fmax(self.reconf_error[active], error[active])
            if stage == 0:
                self.residual = np.maximum(self.residual, momentum_residual(state, self.inertias))
                if calls//4 % rcl.HISTORY_STRIDE == 0:
                    self.save_sample(state, times, None, active, True)
            calls += 1
            return original_dynamics(state, matrices, inverses, rates, a, h, external)

        with patch.object(rcl, "dynamics", observe):
            result = self.original_reconfigure(gammas, self.inertias, with_disturbance=False, **kwargs)
        state = result[0]
        active = elapsed > 0.0
        sigma = np.linalg.svd(cmg.jacobian(state[:, 7:]), compute_uv=False)[:, -1]
        self.reconf_min_sigma[active] = np.minimum(self.reconf_min_sigma[active], sigma[active])
        self.reconf_error[active] = np.fmax(self.reconf_error[active],
                                          np.rad2deg(rcl.quaternion_angle(state[active, :4])))
        self.reconf_min_sigma[~active] = np.nan
        self.residual = np.maximum(self.residual, momentum_residual(state, self.inertias))
        self.save_sample(state, self.offsets+elapsed, None, active, True)
        return result

    def rhs(self, state, times, reference, axes, inertias, inverses, with_disturbance=True,
            null=None, **kwargs):
        """Branch the steering per arm to the existing functions/GSR. Only the true inertia is passed as a matrix per sample."""
        derivative, metrics = np.empty_like(state), np.empty((len(state), 6))
        active = self.active
        for members, law in ((CONSTRAINED, "constrained"), (NULL_ARMS, "mp"), (GSR_ARMS, "gsr")):
            mask = np.isin(self.arms, members)
            if not np.any(mask):
                continue
            arguments = (state[mask], times[mask], reference[mask], axes[mask],
                         self.inertias[mask], self.inverses[mask])
            if law == "gsr":
                rhs, options = gsr_rhs, dict(with_disturbance=False)
            else:
                rhs, options = self.original_rhs, dict(with_disturbance=False,
                    steering=law, null=dict(mode="gradient", gain=1.0) if law == "mp" else None)
            values, diagnostic = rhs(*arguments, **options)
            if not self.final:
                limit = rcl.GIMBAL_RATE_MAX
                try:
                    rcl.GIMBAL_RATE_MAX = np.inf
                    _, unlimited = rhs(*arguments, **options)
                finally:
                    rcl.GIMBAL_RATE_MAX = limit
                kept = np.flatnonzero(mask)[active[mask]]
                self.peak_rate_demand[kept] = np.maximum(self.peak_rate_demand[kept],
                                                       unlimited[active[mask], 2])
            derivative[mask], metrics[mask] = values, diagnostic[:, :6]
            if law == "constrained":
                indices = np.flatnonzero(mask)
                kept = indices[active[mask]]
                self.min_sigma_c[kept] = np.minimum(self.min_sigma_c[kept], diagnostic[active[mask], 6])
        if not self.final:
            self.integral += self.step*rcl.RK_STAGE_WEIGHTS[self.stage]*metrics[:, 1]
            unsaturated = active & (metrics[:, 3] == 0.0)
            self.max_torque_error_unsat[unsaturated] = np.fmax(
                self.max_torque_error_unsat[unsaturated], metrics[unsaturated, 1])
        if self.stage == 0:
            self.residual = np.maximum(self.residual, momentum_residual(state, self.inertias))
            if self.final or self.step_index % rcl.HISTORY_STRIDE == 0:
                self.save_sample(state, times, metrics, active)
        return derivative, metrics


def simulate_selections(selections, arms, states, inertias, offsets, record=None):
    """RK4 fitted to the switch times of each row. Keeps the stage/end settling checks and saturation counts of rcl.

    Each interval has ceil(length/DT) equal steps. Only the reference is evaluated at the nextafter time
    inside the interval; the absolute time of the GSR and the state times are unchanged.
    """
    if record is None:
        record = np.zeros(len(arms), bool)
    recorder = BatchRecorder(selections, arms, inertias, offsets, record)
    plans = [s.plan for s in selections]
    axes = np.array([p.axis for p in plans])
    # gamma of stay is not used for display. A reconfiguration is defined by the given segments, which may be empty.
    gammas = np.array([0.0 if p.gamma is None else p.gamma for p in plans])
    state = recorder.reconfigure(gammas, inertias, with_disturbance=False,
        initial_states=states, time_offsets=offsets,
        reconfiguration_segments=[s.segments for s in selections])[0]
    travel = np.array([sum(t for _, t in s.segments) for s in selections])
    duration = np.array([p.reference.duration for p in plans])
    peak_time = np.array([p.reference.t_acc[-1] for p in plans])
    boundaries = np.stack((np.zeros(len(plans)), peak_time, duration-peak_time,
                           duration, recorder.stops))
    n = len(plans)
    min_sigma, maxima = np.full(n, np.inf), np.zeros((n, 6))
    saturation_time = np.zeros(n)
    settle = np.full((len(SETTLING_BANDS_DEG), n), np.nan)
    recorder.settled_state = np.full_like(state, np.nan)  # state at T_settle (first band), used by T022
    tolerance = np.deg2rad(SETTLING_BANDS_DEG)[:, None]
    for lower, upper in zip(boundaries[:-1], boundaries[1:]):
        lengths = upper-lower
        counts = np.ceil(lengths/rcl.DT).astype(int)
        steps = np.divide(lengths, counts, out=np.zeros(n), where=counts > 0)
        count = int(np.max(counts))
        if count == 0:
            continue
        # Evaluate the trajectory in vector form so that the inner RK loop only reads tables.
        references = np.empty((2*count+1, n, 3))
        for i, plan in enumerate(plans):
            if counts[i] == 0:
                references[:, i] = (plan.theta, 0.0, 0.0)
                continue
            times = lower[i]+np.minimum(np.arange(2*count+1)/2.0, counts[i])*steps[i]
            times = np.clip(times, np.nextafter(lower[i], np.inf), np.nextafter(upper[i], -np.inf))
            references[:, i] = plan.reference.evaluate(times)
        for index in range(count):
            active = index < counts
            step = np.where(active, steps, 0.0)
            local = lower+np.minimum(index, counts)*steps
            endpoint = np.where(index+1 >= counts, upper, lower+(index+1)*steps)
            absolute = offsets+travel+local
            h = step[:, None]
            recorder.active, recorder.step = active, step
            predictors, derivatives, diagnostics = [], [], []
            for stage, fraction in enumerate(rcl.RK_STAGE_FRACTIONS):
                predictor = state if stage == 0 else state+h*fraction*derivatives[-1]
                recorder.stage = stage
                derivative, metrics = recorder.rhs(predictor, absolute+fraction*step,
                    references[2*index+int(2*fraction)], axes, inertias, recorder.inverses,
                    with_disturbance=False)
                predictors.append(predictor)
                derivatives.append(derivative)
                diagnostics.append(metrics)
            stage_errors = [rcl.quaternion_angle(rcl.quaternion_error(recorder.targets, s[:, :4]))
                            for s in predictors]
            bad = np.maximum.reduce(stage_errors)[None, :] > tolerance
            settle[active[None, :] & bad] = np.nan
            k1, k2, k3, k4 = derivatives
            state += h*(k1+2.0*k2+2.0*k3+k4)/6.0
            state[:, :4] /= np.linalg.norm(state[:, :4], axis=-1, keepdims=True)
            error = rcl.quaternion_angle(rcl.quaternion_error(recorder.targets, state[:, :4]))
            settle[active[None, :] & (error[None, :] > tolerance)] = np.nan
            newly = active[None, :] & (error[None, :] <= tolerance) & np.isnan(settle)
            settle = np.where(newly, travel+endpoint, settle)
            recorder.settled_state[newly[0]] = state[newly[0]]
            stage_min = np.minimum.reduce([m[:, 0] for m in diagnostics])
            stage_max = np.maximum.reduce(diagnostics)
            min_sigma[active] = np.minimum(min_sigma[active], stage_min[active])
            maxima[active] = np.maximum(maxima[active], stage_max[active])
            saturation_time += step*(rcl.RK_STAGE_WEIGHTS @ np.stack([m[:, 3] for m in diagnostics]))
            recorder.residual = np.maximum(recorder.residual, momentum_residual(state, inertias))
            recorder.step_index += 1
    recorder.final, recorder.stage, recorder.active = True, 0, np.ones(n, bool)
    final_reference = np.column_stack(([p.theta for p in plans], np.zeros((n, 2))))
    _, metrics = recorder.rhs(state, offsets+travel+recorder.stops, final_reference,
                              axes, inertias, recorder.inverses, with_disturbance=False)
    min_sigma, maxima = np.minimum(min_sigma, metrics[:, 0]), np.maximum(maxima, metrics)
    rows = [dict(T_settle=float(settle[0, i]), T_settle_b0p05=float(settle[1, i]),
        T_settle_b0p2=float(settle[2, i]), settled=bool(np.isfinite(settle[0, i])),
        reconfiguration_time=float(travel[i]), end_time=float(travel[i]+recorder.stops[i]),
        min_sigma=float(min_sigma[i]), max_torque_error=float(maxima[i, 1]),
        max_tracking_error_deg=float(np.rad2deg(maxima[i, 5])), peak_momentum=float(maxima[i, 4]),
        sat_time_s=float(saturation_time[i]),
        rate_saturation_fraction=float(saturation_time[i]/recorder.stops[i])) for i in range(n)]
    return rcl.SimulationBatch(rows, state, {}), recorder


def simulate_isolated(selections, arms, states, inertias, offsets, record):
    """Rerun row by row from the initial states only after a batch exception. A nonfinite final state fails that row only."""
    try:
        batch, recorder = simulate_selections(selections, arms, states, inertias, offsets, record)
        results = [(batch, recorder, i, "") for i in range(len(arms))]
    except Exception as batch_error:
        results = []
        for i, arm in enumerate(arms):
            try:
                batch, recorder = simulate_selections([selections[i]], [arm], states[i:i+1],
                    inertias[i:i+1], offsets[i:i+1], record[i:i+1])
                results.append((batch, recorder, 0, ""))
            except Exception as row_error:
                results.append((None, None, 0,
                    f"simulation_batch_failure: {type(batch_error).__name__}: {batch_error}; "
                    f"row retry: {type(row_error).__name__}: {row_error}"))
    return [(batch, recorder, index, error or (
        "simulation_row_failure: nonfinite final state" if not np.all(np.isfinite(batch.final_state[index]))
        else "")) for batch, recorder, index, error in results]


METRIC_FIELDS = ("T_settle", "reconfiguration_time", "sequence_total_time", "peak_H_over_cap",
    "max_torque_error", "int_torque_error", "max_tracking_error_deg", "min_sigma", "min_sigma_c",
    "reconf_min_sigma", "reconf_max_attitude_error_deg", "sat_fraction", "end_family_distance",
    "momentum_residual", "cap", "radius", "maneuver_plan_time", "sequence_time_start", "sequence_time_end",
    "max_torque_error_unsat", "T_settle_b0p05", "T_settle_b0p2", "sat_time_s", "peak_rate_demand")


def base_row(sequence, k, arm, selection):
    """Failed rows have every metric column too. Values that were not run are not replaced by 0."""
    row = dict.fromkeys(METRIC_FIELDS, np.nan)
    row.update(scenario=sequence.scenario, sequence_id=sequence.sequence_id, maneuver_index=k+1,
        arm=arm, axis_x=sequence.axes[k, 0], axis_y=sequence.axes[k, 1], axis_z=sequence.axes[k, 2],
        theta_rad=float(sequence.angles[k]), theta_deg=float(np.rad2deg(sequence.angles[k])),
        gamma_rad=None, gamma_deg=None, selected_gamma=None, candidate=selection.candidate,
        option=selection.option, inertia_redraws=sequence.inertia_redraws,
        profile_mode=selection.profile_mode, profile_window_overshoot=selection.profile_window_overshoot,
        profile_min_ratio=selection.profile_min_ratio,
        plan_time_s=selection.plan_time_s, rate_limited=selection.rate_limited,
        predicted_time_s=selection.predicted_time_s, member_is_larger=selection.member_is_larger,
        radius_over_best=selection.radius_over_best,
        a_cap_exceeds_cone=selection.a_cap_exceeds_cone, settled=False, success=False,
        torque_error_zero=False, exception_ray_count=len(selection.exceptions),
        exception_rays=json.dumps(selection.exceptions), error=selection.error,
        inertia_scales=json.dumps(sequence.inertia_scales.tolist()),
        inertia_rotation_rad=sequence.inertia_rotation,
        inertia_rotation_deg=float(np.rad2deg(sequence.inertia_rotation)),
        J_true=json.dumps(sequence.inertia.tolist()))
    if selection.plan is not None:
        plan = selection.plan
        row.update(cap=plan.r_cap, radius=plan.raw_cap, maneuver_plan_time=plan.reference.duration,
                   reconfiguration_time=plan.reconfiguration_time)
        if arm not in GSR_ARMS and selection.option != "stay":
            row.update(gamma_rad=plan.gamma, gamma_deg=float(np.rad2deg(plan.gamma)),
                       selected_gamma=float(np.rad2deg(plan.gamma)))
    return row


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_sequences(sequences, verbose=True, partial_path=None, profile="robust", start_at_settling=False):
    """Integrate all sequences/arms together for each slew number. Later rows of failed arms are kept too.

    start_at_settling (T022): the next slew starts from the state at T_settle, not at the end of
    the 30 s window. An unsettled slew then ends its sequence.
    """
    rows, histories = [], {}
    states = {(s.sequence_id, a): np.r_[1.0, np.zeros(10)] for s in sequences for a in ARMS}
    clocks = dict.fromkeys(states, 0.0)
    grid = load_null_grid()
    timings = dict(planning=0.0, simulation=0.0)
    history_id = next((s.sequence_id for s in sequences if s.scenario == "representative"),
                      sequences[0].sequence_id)
    with wie_context():
        for k in range(max(len(s.axes) for s in sequences)):
            work = []
            started = time.perf_counter()
            for sequence in sequences:
                if k >= len(sequence.axes):
                    continue
                planner = Planner(sequence.axes[k], sequence.angles[k], grid, profile=profile)
                m_selection = None
                for arm in ARMS:
                    key = (sequence.sequence_id, arm)
                    if states[key] is None:
                        selection = Selection(None, [], 0.0, error="upstream_failure: no continuous state",
                                              profile_mode=profile)
                    else:
                        selection = planner.select(arm, states[key][7:], k == 0, m_selection)
                    if arm == "M":
                        m_selection = selection
                    row = base_row(sequence, k, arm, selection)
                    rows.append(row)
                    if selection.plan is None:
                        states[key] = None
                    else:
                        work.append((sequence, arm, key, selection, row))
            timings["planning"] += time.perf_counter()-started
            if not work:
                if partial_path is not None:
                    write_csv(partial_path, rows)
                continue
            if verbose:
                print(f"Step {k+1}: planned={len(work)}, failed={sum(bool(r['error']) for r in rows)}, "
                      f"planning_wall={timings['planning']:.3f} s", flush=True)
            started = time.perf_counter()
            selections = [w[3] for w in work]
            results = simulate_isolated(selections, [w[1] for w in work],
                np.stack([states[w[2]] for w in work]), np.stack([w[0].inertia for w in work]),
                np.array([clocks[w[2]] for w in work]),
                record=[w[0].sequence_id == history_id and w[1] in PLOT_ARMS for w in work])
            timings["simulation"] += time.perf_counter()-started
            for (sequence, arm, key, selection, row), (batch, recorder, i, error) in zip(work, results):
                if error:
                    row["error"] = error
                    states[key] = None
                    continue
                values, final = batch.rows[i], batch.final_state[i]
                end_time = values["end_time"]
                if start_at_settling and values["settled"]:
                    final, end_time = recorder.settled_state[i], values["T_settle"]
                sigma_c = recorder.min_sigma_c[i] if arm in CONSTRAINED else np.nan
                margin = sigma_c if arm in CONSTRAINED else values["min_sigma"]
                row.update({field: values[field] for field in
                    ("T_settle", "reconfiguration_time", "max_torque_error", "max_tracking_error_deg",
                     "min_sigma", "settled", "T_settle_b0p05", "T_settle_b0p2")})
                row.update(min_sigma_c=sigma_c, peak_H_over_cap=values["peak_momentum"]/selection.plan.r_cap,
                    max_torque_error_unsat=float(recorder.max_torque_error_unsat[i]),
                    torque_error_zero=bool(values["max_torque_error"] <= TORQUE_ZERO_TOL),
                    int_torque_error=float(recorder.integral[i]),
                    reconf_min_sigma=float(recorder.reconf_min_sigma[i]),
                    reconf_max_attitude_error_deg=float(recorder.reconf_error[i]),
                    sat_fraction=values["rate_saturation_fraction"],
                    sat_time_s=values["sat_time_s"], peak_rate_demand=float(recorder.peak_rate_demand[i]),
                    end_family_distance=t011.family_projection(final[7:])[1],
                    success=bool(values["settled"] and (arm in GSR_ARMS or margin >= rcl.SIGMA_FAIL)),
                    momentum_residual=float(recorder.residual[i]), sequence_time_start=clocks[key],
                    sequence_time_end=clocks[key]+end_time)
                # Only the frame is changed, so the residual attitude error to the previous target is kept.
                states[key] = final.copy()
                states[key][:4] = rcl.quaternion_error(recorder.targets[i], final[:4])
                clocks[key] = row["sequence_time_end"]
                if start_at_settling and not values["settled"]:
                    row["error"], states[key] = "unsettled: no state at the settling time", None
                if recorder.history[i]:
                    histories.setdefault(arm, []).append(recorder.history[i])
            if partial_path is not None:
                # sequence_total_time of the partial file is not yet the full sequence sum, so it stays NaN.
                write_csv(partial_path, rows)
            if verbose:
                print(f"Step {k+1} complete: simulation_wall={timings['simulation']:.3f} s", flush=True)
    totals = sequence_totals(rows)
    for row in rows:
        row["sequence_total_time"] = totals[(row["sequence_id"], row["arm"])]
    return rows, histories, timings


def sequence_totals(rows, field="T_settle"):
    """NaN if any slew is unsettled; sums only T_settle, which includes the reconfiguration."""
    grouped = {}
    for row in rows:
        grouped.setdefault((row["sequence_id"], row["arm"]), []).append(row)
    return {key: float(np.sum([r[field] for r in group]))
            if all(np.isfinite(r[field]) and (r["settled"] or field != "T_settle") for r in group)
            else np.nan for key, group in grouped.items()}


def stats(values):
    values = np.asarray(values, float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return "median=nan p10=nan p90=nan n=0"
    median, p10, p90 = np.percentile(finite, [50, 10, 90])
    return f"median={median:.9f} p10={p10:.9f} p90={p90:.9f} n={len(finite)}"


def finite_extreme(values, operation=max):
    return operation((float(x) for x in values if np.isfinite(x)), default=np.nan)


def parameter_lines(quick, profile="robust", sequences=None):
    inputs = (f"representative=1 x {QUICK_MANEUVERS if quick else N_MANEUVERS}, "
              f"Monte Carlo={QUICK_MC if quick else N_MC} x {QUICK_MANEUVERS if quick else N_MANEUVERS}."
              if sequences is None else
              f"representative=excluded; Monte Carlo subset={list(sequences)}, "
              f"maneuvers/sequence={QUICK_MANEUVERS if quick else N_MANEUVERS}.")
    return [f"T016 Wie 2002 inertia; quick={quick}; seed={SEED}; profile_mode={profile}",
        f"beta={BETA_STAR_RAD:.15g} rad ({np.rad2deg(BETA_STAR_RAD):.12f} deg)",
        f"J_nominal [kg m^2]={J_WIE.tolist()}",
        f"h0={H0_WIE} N m s; gimbal_limit={GIMBAL_RATE_LIMIT} rad/s; tau_max={TAU_LIMIT} N m; "
        f"omega_limit={OMEGA_LIMIT_DEG} deg/s", 
        f"KAPPA={rcl.KAPPA}; ETA={rcl.ETA}; sigma_star={rcl.SIGMA_STAR}; sigma_fail={rcl.SIGMA_FAIL}; "
        f"psi={rcl.PSI_DEG} deg; rays=19; R_A={R_A}",
        f"DT={rcl.DT} s; WN={rcl.WN} rad/s; XI={rcl.XI}; settling={rcl.SETTLING_ERROR_DEG} deg; "
        f"tail={rcl.SETTLING_TAIL} s; torque_error_zero <= {TORQUE_ZERO_TOL} N m",
        f"GSR lambda={rcl.LAMBDA0} exp(-{rcl.MU} det(A A^T)); epsilon={GSR_EPSILON} "
        f"sin({GSR_FREQUENCY} t_absolute + {GSR_PHASES.tolist()}); envelope_starts={ENVELOPE_STARTS}",
        "Initial q=(1,0,0,0), omega=0, delta=0, absolute_time=0; with_disturbance=False for all arms.",
        f"Inertia: J_true=(R V) diag(lambda*s) (R V)^T; independent s~U{INERTIA_SCALE_RANGE}; "
        f"uniform sphere rotation axis, angle~U(0,{INERTIA_ROTATION_MAX_DEG}) deg, one sample/sequence; "
        "reject I1+I2<=I3 using only the per-sequence RNG default_rng([SEED, sequence_id]).",
        f"Inputs: uniform sphere slew axes; angle~U{ANGLE_RANGE_DEG} deg; "
        + inputs,
        f"Arms={ARMS}; M/A/B minimize return+reference duration; ties <= {PREDICTED_TIME_TIE_S} s "
        "choose larger planning radius. B/B_eq include stay plus six Guo candidates. "
        "M_max retains the maximum-cone-radius rule.",
        "Maneuver RK4 intervals split at t_peak, D-t_peak, D; equal steps <= DT per interval; "
        "reference stage times use nextafter interior limits. Reconfiguration integration is unchanged."]


def profile_summary_lines(rows):
    """Summarize the new diagnostics with the same units and sample range for full/quick/subset samples."""
    lines = [f"Profile mode: {rows[0]['profile_mode']}",
        "Profile diagnostics over all rows (finite values only; failure rows retained):",
        "peak_rate_demand [rad/s]: maximum over maneuver/tail RK stages before saturation; "
        "B/B_eq include null motion. sat_time_s [s] excludes reconfiguration.",
        "B_eq profile_window_overshoot/profile_min_ratio use its selected native B candidate at "
        "the flown M cap; predicted_time_s retains the native B selection objective. "
        "C-family profile diagnostics are blank. A zero center rate within the cap makes the ratio undefined (NaN)."]
    for arm in ARMS:
        group = [r for r in rows if r['arm'] == arm]
        lines.append(f"{arm} profile diagnostics:")
        for field in ("peak_rate_demand", "sat_time_s"):
            values = [r[field] for r in group]
            lines.append(f"  {field}: {stats(values)} max={finite_extreme(values):.9e}")
        overshoots = [r["profile_window_overshoot"] for r in group if r["profile_window_overshoot"] is not None]
        ratios = [r["profile_min_ratio"] for r in group if r["profile_min_ratio"] is not None]
        lines.append(f"  profile_window_overshoot [h0]: positive_rows={sum(v > 0.0 for v in overshoots)} "
                     f"max={finite_extreme(overshoots):.9e}")
        lines.append(f"  profile_min_ratio: {stats(ratios)} min={finite_extreme(ratios, min):.9e}")
    return lines


def subset_summary_lines(rows, timings, elapsed, sequences):
    """A subset of selected sequences reports only failure/saturation diagnostics, not reduction statistics."""
    lines = [f"Monte Carlo subset: sequences={list(sequences)}; representative excluded."]
    lines.extend(profile_summary_lines(rows))
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        lines.append(f"{arm}: failures={sum(not r['success'] for r in group)}; "
                     f"torque_error_nonzero={sum(not r['torque_error_zero'] for r in group)}; "
                     f"unexecuted={sum(bool(r['error']) for r in group)}")
    lines.extend([f"M/M_max/A rows with max_torque_error > {TORQUE_ZERO_TOL} N m:",
                  "arm sequence maneuver max_torque_error_Nm sat_time_s peak_rate_demand_rad_s peak_H_over_cap"])
    offenders = [r for r in rows if r["arm"] in CONSTRAINED and r["max_torque_error"] > TORQUE_ZERO_TOL]
    for row in offenders:
        lines.append(f"{row['arm']} {row['sequence_id']} {row['maneuver_index']} "
            f"{row['max_torque_error']:.12e} {row['sat_time_s']:.12e} "
            f"{row['peak_rate_demand']:.12e} {row['peak_H_over_cap']:.12e}")
    lines.append(f"Constrained torque-error rows={len(offenders)}")
    for row in rows:
        if row["error"]:
            lines.append(f"Failure sequence={row['sequence_id']} maneuver={row['maneuver_index']} "
                         f"arm={row['arm']}: {row['error']}; rays={row['exception_rays']}")
    lines.append(f"Rows={len(rows)}; failures={sum(not r['success'] for r in rows)}; "
                 f"unexecuted={sum(bool(r['error']) for r in rows)}")
    lines.append(f"Wall time: elapsed={elapsed:.3f} s; planning={timings['planning']:.3f} s; "
                 f"simulation={timings['simulation']:.3f} s")
    return lines


def summary_lines(rows, timings, elapsed, quick, sequences=None):
    if sequences is not None:
        return subset_summary_lines(rows, timings, elapsed, sequences)
    totals = sequence_totals(rows)
    representative = [r for r in rows if r["scenario"] == "representative"]
    mc = [r for r in rows if r["scenario"] == "monte_carlo"]
    lines = profile_summary_lines(rows) + ["Time: sequence_total_time=sum(T_settle), reconfiguration counted once; "
             "absolute clocks include each complete 30 s tail.", "Representative sequence:",
             "arm total_s failures max_torque_error_Nm"]
    for arm in ARMS:
        group = [r for r in representative if r["arm"] == arm]
        lines.append(f"{arm} {totals[(0, arm)]:.9f} {sum(not r['success'] for r in group)} "
                     f"{finite_extreme(r['max_torque_error'] for r in group):.9e}")
    lines.append("maneuver angle_deg " + " ".join(f"{a}_T_settle_s" for a in ARMS))
    for k in sorted({r["maneuver_index"] for r in representative}):
        group = {r["arm"]: r for r in representative if r["maneuver_index"] == k}
        lines.append(f"{k} {group['M']['theta_deg']:.9f} " +
                     " ".join(f"{group[a]['T_settle']:.9f}" for a in ARMS))
    for arm in ("A", "B", "C", "CR"):
        lines.append(f"Representative M/{arm}={totals[(0, 'M')]/totals[(0, arm)]:.9f}")
    lines.append("Monte Carlo (finite time statistics exclude unsettled sequences; failures are retained):")
    mc_ids = sorted({r["sequence_id"] for r in mc})
    redraws = {r["sequence_id"]: r["inertia_redraws"] for r in mc}
    full_redraws = [s.inertia_redraws for s in make_scenarios(False)[1:]]
    lines.append(f"Inertia redraws: sequences={sum(value > 0 for value in redraws.values())} "
                 f"of {len(redraws)} simulated MC sequences; max_attempts={max(redraws.values(), default=0)}. "
                 f"Full {len(full_redraws)}-input sample (sampling only): "
                 f"redrawn_sequences={sum(value > 0 for value in full_redraws)}; "
                 f"max_attempts={max(full_redraws)}.")
    lines.append("Inertia sampling: retain the v3 main RNG stream; reject only triangle-inequality "
                 "violations and resample with default_rng([SEED, sequence_id]) until I1+I2>I3.")
    for arm in ARMS:
        group = [r for r in mc if r["arm"] == arm]
        times = [totals[(i, arm)] for i in mc_ids]
        lines.append(f"{arm}: total_s {stats(times)} excluded_sequences={sum(not np.isfinite(t) for t in times)}; "
                     f"failures={sum(not r['success'] for r in group)}; "
                     f"torque_error_nonzero={sum(not r['torque_error_zero'] for r in group)}; "
                     f"unexecuted={sum(bool(r['error']) for r in group)}")
        fields = ("max_torque_error", "max_tracking_error_deg", "sat_fraction")
        if arm in GSR_ARMS:
            fields += ("max_torque_error_unsat",)
        for field in (*fields, "plan_time_s", "end_family_distance"):
            values = [r[field] for r in group]
            lines.append(f"  {field}: {stats(values)} max={finite_extreme(values):.9e}")
        lines.append(f"  reconf_min_sigma={finite_extreme((r['reconf_min_sigma'] for r in group), min):.9e}; "
            f"reconf_max_attitude_error_deg={finite_extreme(r['reconf_max_attitude_error_deg'] for r in group):.9e}; "
            f"a_cap_exceeds_cone={sum(r['a_cap_exceeds_cone'] for r in group)}; "
            f"rate_limited={sum(r['rate_limited'] for r in group)}; "
            f"exception_rays={sum(r['exception_ray_count'] for r in group)}")
    lines.append("Prespecified paired sequence gain g=1-sum(T_left)/sum(T_right), Monte Carlo, both settled:")
    comparisons = (("M", "A"), ("M_max", "A"), ("M", "M_max"), ("M", "B"), ("M", "C"), ("M", "CR"))
    for lower in (1, 3):
        ids = [i for i in mc_ids if lower <= i <= N_MC]
        population = [r for r in mc if r["sequence_id"] in ids]
        lines.append(f"Sample sequences {lower}-{N_MC}: available_sequences={len(ids)} "
                     "(quick does not provide sequences 3-100)." if quick else
                     f"Sample sequences {lower}-{N_MC}: available_sequences={len(ids)}.")
        m_failures = sum(not r["success"] for r in population if r["arm"] == "M")
        for left, right in comparisons:
            gains = [1.0-totals[(i, left)]/totals[(i, right)] for i in ids
                     if np.isfinite(totals[(i, left)]) and np.isfinite(totals[(i, right)])]
            extra = (f" {left}_failed_maneuvers={sum(not r['success'] for r in population if r['arm'] == left)}"
                     if left != "M" else "")
            lines.append(f"{left} vs {right}: {stats(gains)} excluded_sequences={len(ids)-len(gains)} "
                         f"M_failed_maneuvers={m_failures}{extra}")
    for field, band in (("T_settle_b0p05", 0.05), ("T_settle_b0p2", 0.2)):
        auxiliary_totals = sequence_totals(mc, field)
        for lower in (1, 3):
            ids = [i for i in mc_ids if lower <= i <= N_MC]
            gains = [1.0-auxiliary_totals[(i, "M")]/auxiliary_totals[(i, "A")] for i in ids
                     if np.isfinite(auxiliary_totals[(i, "M")]) and np.isfinite(auxiliary_totals[(i, "A")])]
            failures = sum(not r["success"] for r in mc if r["arm"] == "M" and r["sequence_id"] in ids)
            lines.append(f"Auxiliary band={band} deg sequences {lower}-{N_MC} M vs A: "
                         f"{stats(gains)} excluded_sequences={len(ids)-len(gains)} M_failed_maneuvers={failures}")
    for arm in NULL_ARMS:
        for label, population in (("all", rows), ("representative", representative), ("monte_carlo", mc)):
            selected = [r for r in population if r["arm"] == arm and r["option"]]
            stayed = sum(r["option"] == "stay" for r in selected)
            fraction = stayed/len(selected) if selected else np.nan
            lines.append(f"{arm} {label}: stay_count={stayed} selected_maneuvers={len(selected)} "
                         f"stay_fraction={fraction:.9f}")
    lines.append("M smaller-member selection (denominator: M maneuvers with a selected member):")
    for label, population in (("all", rows), ("representative", representative), ("monte_carlo", mc)):
        selected = [r for r in population if r["arm"] == "M" and r["member_is_larger"] is not None]
        smaller = [r for r in selected if not r["member_is_larger"]]
        ratios = [r["radius_over_best"] for r in smaller]
        fraction = len(smaller)/len(selected) if selected else np.nan
        lines.append(f"{label}: smaller_member_count={len(smaller)} selected_maneuvers={len(selected)} "
                     f"fraction={fraction:.9f}; radius_over_best {stats(ratios)} "
                     f"min={finite_extreme(ratios, min):.9f}")
    lines.append("Angle breakdown, Monte Carlo paired maneuvers, both settled:")
    lookup = {(r["sequence_id"], r["maneuver_index"], r["arm"]): r for r in mc}
    for lower, upper in ((30, 50), (50, 70), (70, 90)):
        for arm in ("A", "B", "C", "CR"):
            candidates = [r for r in mc if r["arm"] == "M" and lower <= r["theta_deg"]
                          and (r["theta_deg"] < upper or upper == 90 and r["theta_deg"] <= upper)]
            gains = []
            for left in candidates:
                right = lookup[(left["sequence_id"], left["maneuver_index"], arm)]
                if left["settled"] and right["settled"]:
                    gains.append(1.0-left["T_settle"]/right["T_settle"])
            lines.append(f"[{lower},{upper}{']' if upper == 90 else ')'} deg M vs {arm}: "
                         f"{stats(gains)} excluded_maneuvers={len(candidates)-len(gains)}")
    lines.append("Equal-limit comparison (X/M total-time ratio; maxima over all maneuvers in scope):")
    for label, population in (("representative", representative), ("monte_carlo", mc)):
        ids = sorted({r["sequence_id"] for r in population})
        for arm in ("B_eq", "C_eq", "CR_eq"):
            ratios = [totals[(i, arm)]/totals[(i, "M")] for i in ids
                      if np.isfinite(totals[(i, arm)]) and np.isfinite(totals[(i, "M")])]
            group = [r for r in population if r["arm"] == arm]
            lines.append(f"{label} {arm}/M: {stats(ratios)} excluded_sequences={len(ids)-len(ratios)}; "
                f"max_torque_error={finite_extreme(r['max_torque_error'] for r in group):.9e} N m; "
                f"max_tracking_error={finite_extreme(r['max_tracking_error_deg'] for r in group):.9e} deg; "
                f"failures={sum(not r['success'] for r in group)}")
    exceptions = {(r["sequence_id"], r["maneuver_index"], json.dumps(e, sort_keys=True))
                  for r in rows for e in json.loads(r["exception_rays"])}
    lines.append(f"Rows={len(rows)}; failures={sum(not r['success'] for r in rows)}; "
                 f"unexecuted={sum(bool(r['error']) for r in rows)}; unique_exception_rays={len(exceptions)}; "
                 f"max_momentum_residual={finite_extreme(r['momentum_residual'] for r in rows):.12e} h0")
    for row in rows:
        if row["error"]:
            lines.append(f"Failure sequence={row['sequence_id']} maneuver={row['maneuver_index']} "
                         f"arm={row['arm']}: {row['error']}; rays={row['exception_rays']}")
    lines.extend([f"Wall time: elapsed={elapsed:.3f} s; planning={timings['planning']:.3f} s; "
                  f"simulation={timings['simulation']:.3f} s",
        "Assumptions: no state projection at return; residual pointing error is preserved when rebasing "
        "to the previous target. Return is exactly torque-free only on the H=0 lines; actual errors are measured.",
        "plan_time_s charges each arm the measured shared prerequisite computation, including M planning "
        "for equal-limit arms; shared costs are not summed to estimate wall time.",
        "B_eq applies B candidate selection to its own current delta using native B references; "
        "predicted_time_s records that selection objective. Its flown reference/cap are M's; "
        "radius_over_best compares the native B candidate radii. C-family candidate fields are blank.",
        "A with no eligible member retains the larger-cone member and a_cap_exceeds_cone=True. "
        "Equal predicted times use larger planning radius, then original candidate order for exact radius ties.",
        "Momentum residual uses accepted RK4 states/endpoints, including reconfiguration, not RK predictor stages.",
        "Numerical planning exceptions invalidate the affected cone/arm; subsequent unavailable states remain failure rows. "
        "Integration exceptions trigger individual row retries from the original states; nonfinite final states fail only that row."])
    if quick:
        factor = (N_MC+1)*N_MANEUVERS/((QUICK_MC+1)*QUICK_MANEUVERS)
        lines.append(f"Full runtime estimate (linear scenario-maneuver scaling x{factor:.9f}): "
                     f"{elapsed*factor:.3f} s ({elapsed*factor/3600:.3f} h). "
                     "Batch size, dimple incidence and later states affect runtime. Full mode was not run.")
    return lines


def save_figures(rows, histories, sequence_path, times_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sequence_id = next((r["sequence_id"] for r in rows if r["scenario"] == "representative"),
                       rows[0]["sequence_id"])
    label = "representative sequence" if sequence_id == 0 else f"Monte Carlo sequence {sequence_id} (subset)"
    plotted = [r for r in rows if r["sequence_id"] == sequence_id]
    fig, panels = plt.subplots(4, 1, figsize=(12, 12), sharex=True, constrained_layout=True)
    for color, arm in zip(plt.rcParams["axes.prop_cycle"].by_key()["color"], PLOT_ARMS):
        for index, segment in enumerate(histories.get(arm, [])):
            times = [h["t"] for h in segment]
            arm_label = arm if index == 0 else None
            for panel, field in zip(panels, ("error_deg", "momentum", "torque_error", "sigma")):
                values = np.array([h[field] for h in segment])
                if field == "error_deg":
                    values = np.maximum(values, PLOT_ERROR_FLOOR_DEG)
                panel.plot(times, values, color=color, label=arm_label, linewidth=1.0)
            panels[1].plot(times, [h["cap"] for h in segment], color=color, linestyle="--", linewidth=0.8)
            if arm in CONSTRAINED:
                panels[3].plot(times, [h["sigma_c"] for h in segment], color=color, linestyle=":", linewidth=0.8)
    panels[0].set_yscale("log")
    panels[0].axhline(rcl.SETTLING_ERROR_DEG, color="gray", linestyle=":", linewidth=0.8)
    panels[0].legend(ncol=len(PLOT_ARMS))
    for panel, label in zip(panels, ("Target attitude error [deg] (display floor 1e-8)", "|h| / h0; dashed: cap",
                                    "Torque error [N m]", "sigma_min [h0/rad]; dotted: sigma_c")):
        panel.set_ylabel(label)
        panel.grid(alpha=0.25)
    panels[-1].set_xlabel("Absolute sequence time [s], including settling tails")
    fig.suptitle(f"Wie 2002 inertia: {label} (return gaps have no torque command)")
    fig.savefig(sequence_path, dpi=FIGURE_DPI)
    plt.close(fig)
    indices = sorted({r["maneuver_index"] for r in plotted})
    lookup = {(r["maneuver_index"], r["arm"]): r for r in plotted}
    fig, panel = plt.subplots(figsize=(11, 5), constrained_layout=True)
    width = 0.8/len(PLOT_ARMS)
    for j, arm in enumerate(PLOT_ARMS):
        values = [lookup[(k, arm)]["T_settle"] for k in indices]
        positions = np.array(indices)+(j-(len(PLOT_ARMS)-1)/2)*width
        panel.bar(positions, values, width=width, label=arm)
        for x, value in zip(positions, values):
            if not np.isfinite(value):
                panel.text(x, 0.0, "fail", rotation=90, va="bottom", ha="center")
    panel.set(xlabel="Maneuver", ylabel="T_settle [s], including reconfiguration", xticks=indices)
    panel.legend(ncol=len(PLOT_ARMS))
    fig.suptitle(f"Wie 2002 inertia: {label}")
    fig.savefig(times_path, dpi=FIGURE_DPI)
    plt.close(fig)


def parse_sequences(value):
    try:
        sequences = sorted({int(item) for item in value.split(",")})
    except ValueError as error:
        raise argparse.ArgumentTypeError("--sequences expects comma-separated Monte Carlo IDs") from error
    if not sequences or any(i < 1 or i > N_MC for i in sequences):
        raise argparse.ArgumentTypeError(f"--sequences IDs must be in 1..{N_MC} (representative excluded)")
    return sequences


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--profile", choices=PROFILE_MODES, default="robust")
    parser.add_argument("--sequences", type=parse_sequences, help="Comma-separated Monte Carlo sequence IDs")
    parser.add_argument("--dt", type=float, default=rcl.DT, help="Maximum RK4 step [s] (default: %(default)s)")
    args = parser.parse_args(argv)
    if not (args.quick or args.full or args.sequences is not None):
        parser.error("one of --quick, --full or --sequences is required")
    if not np.isfinite(args.dt) or args.dt <= 0.0:
        parser.error("--dt must be finite and positive")
    prefix = PREFIX+("quick_" if args.quick else "")
    if args.sequences is not None:
        prefix += "subset_"
    if args.profile != "robust":
        prefix += args.profile+"_"
    if args.dt != rcl.DT:
        prefix += "dt"+np.format_float_positional(args.dt, trim="-").replace(".", "p")+"_"
    with timestep_context(args.dt):
        options = {}
        if args.profile != "robust":
            options["profile"] = args.profile
        if args.sequences is not None:
            options["sequences"] = args.sequences
        run_demo(args.quick, prefix, **options)


def run_demo(quick, prefix, profile="robust", sequences=None):
    if not prefix.startswith(PREFIX):
        raise ValueError(f"Output prefix must start with {PREFIX}")
    parameters = parameter_lines(quick, profile, sequences)
    print("\n".join(parameters), flush=True)
    started = time.perf_counter()
    csv_path = ROOT / f"results/data/{prefix}maneuvers.csv"
    partial_path = ROOT / f"results/data/{prefix}maneuvers_partial.csv"
    summary_path = ROOT / f"results/data/{prefix}summary.txt"
    sequence_path = ROOT / f"results/figures/{prefix}sequence.png"
    times_path = ROOT / f"results/figures/{prefix}times.png"
    rows, histories, timings = run_sequences(make_scenarios(quick, sequences), partial_path=partial_path,
                                           profile=profile)
    write_csv(csv_path, rows)
    save_figures(rows, histories, sequence_path, times_path)
    summary = summary_lines(rows, timings, time.perf_counter()-started, quick, sequences)
    summary_path.write_text("\n".join(parameters+summary)+"\n", encoding="utf-8")
    partial_path.unlink()
    print("\n".join(summary), flush=True)
    print("Outputs: " + ", ".join(str(p.relative_to(ROOT)) for p in
                                  (csv_path, summary_path, sequence_path, times_path)), flush=True)


if __name__ == "__main__":
    main()
