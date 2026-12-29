"""T005 robust MP reach and batched closed-loop four-SGCMG maneuvers.

Units: normalized momentum radii [h0], physical momentum [N m s], time [s],
angles [rad] internally. Assumptions: initially zero total momentum, immediate
gimbal-rate tracking, no acceleration limit, no null motion by default. A finite 19-ray
MP cone approximates, but does not certify, the closed-loop gimbal trajectory.
The SR parameters are fixed. Guo's inertia is reported separately because it
is outside the default direction/radius design envelope.

Run --part all --quick for the prescribed small calculation. Sensitivity runs
use --psi-deg and --sigma-star separately; no implicit parameter sweep occurs.
"""

import argparse
import csv
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import time

import numpy as np

import cmg_pyramid as cmg
from rate_limited_time import (J as J0, H0, GIMBAL_RATE_MAX, TAU_MAX, R0,
                               DR, R_MAX, acceleration_integrals, family,
                               fibonacci_sphere, minimum_time,
                               momentum_directions)

PSI_DEG = 10.0
SIGMA_STAR = 0.2  # normalized h0/rad
SIGMA_FAIL = 0.02  # normalized h0/rad
KAPPA = 1.0 / 1.15
ETA = 0.8
WN = 0.5  # rad/s
XI = 0.9
LAMBDA0 = 0.01
MU = 10.0
DT = 0.01  # s
SETTLING_TAIL = 30.0  # s
SETTLING_ERROR_DEG = 0.1
STRATUM_RADIUS = 2.4  # h0
B19_RADIUS = 1.9  # h0
N_AXES = 200
QUICK_N_AXES = 30
GAMMA_STEP_DEG = 10.0
QUICK_GAMMA_STEP_DEG = 30.0
TARGETS_PER_STRATUM = 24
QUICK_TARGETS_PER_STRATUM = 4
THETA_DEG = (90.0, 180.0)
QUICK_THETA_DEG = (90.0,)
RANDOM_SEED = 20261125
RANDOM_INERTIA_FRACTION = 0.1
DELTA_J_GUO = np.array([[115.0, 250.0, -250.0],
                        [250.0, 400.0, -300.0],
                        [-250.0, -300.0, -360.0]])  # kg m**2
PLANS = ("B0", "B19", "D0", "R")
GAIN_PAIRS = (("D0", "B0"), ("R", "B0"), ("R", "D0"),
              ("R", "B19"), ("B19", "B0"))
DESIGN_CASES = (1, 3, 4, 5)
OUTPUT_DATE = "20261125"
ROOT = Path(__file__).resolve().parents[1]
HISTORY_STRIDE = 10
FIGURE_DPI = 160
HIST_BINS = 20
MOMENTUM_BINS = (0.0, 0.3, 1.0, 2.0, np.inf)  # normalized h0, for optional ray diagnostics
H_DIRECTION_ZERO_TOL = 64.0*np.finfo(float).eps  # h0; undefined direction at numerical zero
RK_STAGE_FRACTIONS = np.array([0.0, 0.5, 0.5, 1.0])
RK_STAGE_WEIGHTS = np.array([1.0, 2.0, 2.0, 1.0])/6.0
CONSTRAINT_E = np.array([1.0, -1.0, 1.0, -1.0])
CONSTRAINT_T = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0],
                         [1.0, -1.0, 0.0], [1.0, 0.0, -1.0]])
CONSTRAINT_COLUMN_NORMS = np.linalg.norm(CONSTRAINT_T, axis=0)
CONSTRAINED_STEP_FACTOR = 0.25  # normalized h0: substep <= factor * sigma_c**2
MODE_PAIR_GAMMAS_DEG = {0: (0, -180), 1: (120, -60), 2: (60, -120)}
PARAMETER_BOX_LIMIT = np.pi/2.0  # rad; the member box is open
MEMBER_GAMMA_ATOL = 1e-12  # rad; only identifies equivalent Guo candidates
MEMBER_P_PLUS = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0],
                          [0.0, 0.0, 0.0, -1.0], [0.0, 1.0, 0.0, 0.0]])
MEMBER_P_MINUS = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0],
                           [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0]])
CONSTRAINT_PINV = np.diag([1.0/4.0, 1.0/2.0, 1.0/2.0]) @ CONSTRAINT_T.T
MEMBER_GAMMAS = np.deg2rad([0.0, 180.0, 120.0, -60.0, -120.0, 60.0])
MEMBER_PERMUTATIONS = np.stack((np.eye(4), np.eye(4), MEMBER_P_PLUS, MEMBER_P_PLUS,
                                MEMBER_P_MINUS, MEMBER_P_MINUS))
MEMBER_OFFSETS = np.array([np.zeros(4), np.full(4, np.pi),
                           (2.0*np.pi/3.0)*CONSTRAINT_E,
                           (2.0*np.pi/3.0)*CONSTRAINT_E+np.pi,
                           -(2.0*np.pi/3.0)*CONSTRAINT_E,
                           -(2.0*np.pi/3.0)*CONSTRAINT_E+np.pi])  # rad
MEMBER_COORDINATE_MAPS = CONSTRAINT_PINV @ MEMBER_PERMUTATIONS.swapaxes(-1, -2)


def member_coordinates(delta, gamma):
    """Return member x (...,3) [rad] from delta (...,4) and Guo gamma (...) [rad].

    Broadcast delta/gamma batch dimensions. The six members use
    x=T^+ P_k^T wrap(delta-b_k); 180 and -180 deg identify the same member.
    Assumption: this chart is used for the prescribed member's trajectory,
    not to select a different member after leaving its open parameter box.
    """
    gamma = np.asarray(gamma, float)
    difference = np.abs(cmg.wrap(gamma[..., None]-MEMBER_GAMMAS))
    indices = np.argmin(difference, axis=-1)
    if np.any(np.min(difference, axis=-1) > MEMBER_GAMMA_ATOL):
        raise ValueError("Member coordinates require one of the six Guo gammas.")
    relative = cmg.wrap(np.asarray(delta, float)-MEMBER_OFFSETS[indices])
    return (MEMBER_COORDINATE_MAPS[indices] @ relative[..., None])[..., 0]


def guo_table1_pair(directions):
    """Map nonzero momentum directions (n,3) [1] to Guo Table 1 pair IDs (n,) [int]."""
    directions = np.asarray(directions, float)
    unit = directions / np.linalg.norm(directions, axis=-1, keepdims=True)
    theta = np.arccos(np.clip(unit[..., 2], -1.0, 1.0))
    phi = np.mod(np.arctan2(unit[..., 1], unit[..., 0]), 2.0*np.pi)
    polar = (theta <= cmg.BETA_RAD) | (theta >= np.pi-cmg.BETA_RAD)
    pair_two = (phi < np.pi/2.0) | ((phi >= np.pi) & (phi < 3.0*np.pi/2.0))
    return np.where(polar, 0, np.where(pair_two, 2, 1))


def nearest_axis_pair(directions):
    """Map momentum directions (n,3) [1] to nearest unsigned dominant-axis IDs (n,) [int]."""
    axes = np.array([[0.0, 0.0, 1.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0]])
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    return np.argmax(np.abs(np.asarray(directions, float) @ axes.T), axis=-1)


@dataclass
class PathProfiles:
    """MP radii [h0], optional center rates [h0/s], reach [h0], residual [h0]."""

    radii: np.ndarray
    rdot_max: np.ndarray | None
    r_reach: np.ndarray
    max_momentum_error: float
    deltas: np.ndarray | None = None  # rad; NaN after the last accepted radius


@dataclass
class ReachMap:
    """Axes/directions [1], gammas [rad], inertia [kg m2], radii/profiles [h0]."""

    axes: np.ndarray
    gammas: np.ndarray
    directions: np.ndarray
    inertia: np.ndarray
    center: PathProfiles
    robust: np.ndarray
    baseline: np.ndarray
    strata: np.ndarray
    psi_deg: float
    sigma_star: float


def cone_directions(directions, psi_deg=PSI_DEG):
    """Map directions (..., 3) [1], half-angle [deg] to 19 unit rays (..., 19, 3).

    Ray order is center, six rays at psi/2, twelve rays at psi. A coordinate
    least aligned with the center fixes a deterministic perpendicular basis.
    """
    directions = np.asarray(directions, dtype=float)
    center = directions / np.linalg.norm(directions, axis=-1, keepdims=True)
    seed = np.eye(3)[np.argmin(np.abs(center), axis=-1)]
    u = np.cross(center, seed)
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    v = np.cross(center, u)
    rings = [center[..., None, :]]
    for count, angle in ((6, np.deg2rad(psi_deg) / 2.0),
                         (12, np.deg2rad(psi_deg))):
        azimuth = np.arange(count) * (2.0 * np.pi / count)
        tangent = (np.cos(azimuth)[:, None] * u[..., None, :]
                   + np.sin(azimuth)[:, None] * v[..., None, :])
        rings.append(np.cos(angle) * center[..., None, :] + np.sin(angle) * tangent)
    return np.concatenate(rings, axis=-2)


def mp_derivative(delta, directions, sigma_star):
    """Return derivatives (n,4) [rad/h0], valid (n,) for states [rad], rays [1].

    sigma_star [h0/rad] is explicit; a rejected state has zero derivative.
    """
    a = cmg.jacobian(delta)
    transpose = a.swapaxes(-1, -2)
    gram = a @ transpose
    regular = np.linalg.eigvalsh(gram)[:, 0] >= sigma_star**2
    derivative = np.zeros_like(delta)
    if np.any(regular):
        dual = np.linalg.solve(gram[regular], directions[regular, :, None])
        derivative[regular] = (transpose[regular] @ dual)[..., 0]
    return derivative, regular


def constrained_margin(matrix):
    """Map M=A T (...,3,3) [h0/rad] to sigma_c (...) [h0/rad].

    T=Q D has orthonormal Q and diagonal D=column norms of T. Therefore
    ||T M^-1||_2=||(M D^-1)^-1||_2, including the zero-margin singular limit.
    This avoids forming an inverse and remains defined at a fold.
    """
    orthogonal_map = matrix / CONSTRAINT_COLUMN_NORMS
    return np.linalg.svd(orthogonal_map, compute_uv=False)[..., -1]


def constrained_derivative(delta, directions, sigma_star):
    """Return k (n,4) [rad/h0], valid (n,) [bool], sigma_c (n,) [h0/rad].

    Inputs: delta (n,4) [rad], unit directions (n,3) [1], sigma_star [h0/rad].
    k=T (A T)^-1 d preserves e.delta. Rejected states have zero derivative.
    """
    delta = np.asarray(delta, float)
    matrix = cmg.jacobian(delta) @ CONSTRAINT_T
    sigma_c = constrained_margin(matrix)
    regular = (sigma_c >= sigma_star) & (sigma_c > 0.0)
    derivative = np.zeros_like(delta)
    if np.any(regular):
        reduced = np.linalg.solve(matrix[regular], np.asarray(directions)[regular, :, None])
        derivative[regular] = (CONSTRAINT_T @ reduced)[..., 0]
    return derivative, regular, sigma_c


def constrained_path_step(delta, directions, derivative, step, sigma_star, parameter_box=False):
    """Advance one reporting interval [h0]; return delta [rad], k [rad/h0], valid [bool].

    Inputs are accepted states/k (n,4), unit rays (n,3), step [h0], margin [h0/rad].
    Assumption: internal RK4 substeps resolve folds while DR reporting points
    and the stage/endpoint sigma_c acceptance rule stay unchanged. In unit-h0
    kinematics, ||d(AQ)/dr|| <= ||k|| <= 1/sigma_c; a substep <= sigma_c**2/4
    limits the margin change before a fold can be crossed unnoticed.
    parameter_box=True also rejects stages/endpoints outside the member box.
    Assumption: the unwrapped lift preserves e.delta=4*gamma from family(gamma).
    """
    delta, derivative = delta.copy(), derivative.copy()
    remaining = np.full(len(delta), step)
    accepted = np.ones(len(delta), dtype=bool)
    if parameter_box:
        gammas = delta @ CONSTRAINT_E / (CONSTRAINT_E @ CONSTRAINT_E)
        accepted &= np.max(np.abs(member_coordinates(delta, gammas)), axis=-1) < PARAMETER_BOX_LIMIT
    while np.any(accepted & (remaining > 0.0)):
        indices = np.flatnonzero(accepted & (remaining > 0.0))
        x, rays, k1 = delta[indices], directions[indices], derivative[indices]
        if step <= CONSTRAINED_STEP_FACTOR*sigma_star**2:
            # The acceptance margin already guarantees this whole interval is small enough.
            substep = remaining[indices]
        else:
            sigma_c = constrained_margin(cmg.jacobian(x) @ CONSTRAINT_T)
            substep = np.minimum(remaining[indices], CONSTRAINED_STEP_FACTOR*sigma_c**2)
        h = substep[:, None]
        k2, ok2, _ = constrained_derivative(x+h*k1/2.0, rays, sigma_star)
        k3, ok3, _ = constrained_derivative(x+h*k2/2.0, rays, sigma_star)
        k4, ok4, _ = constrained_derivative(x+h*k3, rays, sigma_star)
        end = x+h*(k1+2.0*k2+2.0*k3+k4)/6.0
        end_k, ok_end, _ = constrained_derivative(end, rays, sigma_star)
        valid = ok2 & ok3 & ok4 & ok_end
        if parameter_box:
            stages = np.stack((x+h*k1/2.0, x+h*k2/2.0, x+h*k3, end))
            coordinates = member_coordinates(stages, gammas[indices])
            valid &= np.all(np.max(np.abs(coordinates), axis=-1) < PARAMETER_BOX_LIMIT, axis=0)
        accepted[indices[~valid]] = False
        kept = indices[valid]
        delta[kept], derivative[kept] = end[valid], end_k[valid]
        remaining[kept] -= substep[valid]
    return delta, derivative, accepted


def radial_rate(derivative):
    """Map MP derivatives (...,4) [rad/h0] to physical maximum radial rate [h0/s]."""
    return np.minimum(TAU_MAX / H0,
                      GIMBAL_RATE_MAX / np.max(np.abs(derivative), axis=-1))


def gradient_null_derivative(delta, directions, sigma_star, null_gain):
    """Return radial derivatives (n,4) [rad/h0], valid flags and rates (n,) [h0/s].

    Inputs: gimbals (n,4) [rad], unit rays (n,3) [1], sigma_star [h0/rad],
    null_gain [rad/s per unit determinant gradient]. Acceptance uses only
    sigma_min(A). Assumption: radial speed is the maximum allowed by the MP
    torque term; gradient null rates use only its remaining gimbal headroom.
    """
    a = cmg.jacobian(delta)
    transpose = a.swapaxes(-1, -2)
    gram = a @ transpose
    regular = np.linalg.eigvalsh(gram)[:, 0] >= sigma_star**2
    derivative = np.zeros_like(delta)
    rates = np.zeros(len(delta))
    if np.any(regular):
        dual = np.linalg.solve(gram[regular], directions[regular, :, None])
        torque_derivative = (transpose[regular] @ dual)[..., 0]
        rates[regular] = radial_rate(torque_derivative)
        null_rates = null_motion(delta[regular], dict(mode="gradient", gain=null_gain),
                                 a[regular], gram[regular])
        combined, _ = combine_null_rates(torque_derivative*rates[regular, None], null_rates)
        derivative[regular] = combined/rates[regular, None]
    return derivative, regular, rates


def trace_paths(delta0, directions, sigma_star=SIGMA_STAR, store_rates=True,
                store_deltas=False, steering="mp", null_gain=0.0, parameter_box=False):
    """Integrate broadcast initial gimbals (...,4) [rad], unit rays (...,3) [1].

    Return PathProfiles with DR [h0] spacing, stopping at R_MAX [h0]. Reject
    an entire RK4 step if any stage or endpoint is below sigma_star [h0/rad].
    store_rates=False retains only reach and residual, avoiding a large cone
    rate array. The acceptance rule is identical to rate_limited_time.py.
    store_deltas=True also stores (..., nr, 4) gimbals [rad], with NaN padding
    beyond each last accepted radius; the initial state is stored at r=0.
    steering='constrained' uses sigma_c and T (A T)^-1; the default is MP.
    null_gain > 0 [rad/s per unit D-gradient] enables the MP gradient-null
    quasi-static path. Stored radial rates come from its MP torque term.
    parameter_box=True adds member-box acceptance for constrained paths only.
    """
    if steering not in ("mp", "constrained"):
        raise ValueError(f"Unknown steering: {steering}")
    if parameter_box and steering != "constrained":
        raise ValueError("parameter_box requires constrained steering.")
    if not np.isfinite(null_gain) or null_gain < 0.0:
        raise ValueError("null_gain must be finite and nonnegative.")
    if steering == "constrained" and null_gain > 0.0:
        raise ValueError("Constrained steering does not allow null motion.")
    path_derivative = mp_derivative if steering == "mp" else constrained_derivative
    if null_gain > 0.0:
        path_derivative = partial(gradient_null_derivative, null_gain=null_gain)
    delta0, directions = np.asarray(delta0, float), np.asarray(directions, float)
    shape = np.broadcast_shapes(delta0.shape[:-1], directions.shape[:-1])
    delta = np.broadcast_to(delta0, shape + (4,)).reshape(-1, 4).copy()
    directions = np.broadcast_to(directions, shape + (3,)).reshape(-1, 3)
    initial_h = cmg.H(delta)
    radii = np.linspace(0.0, R_MAX, int(round(R_MAX / DR)) + 1)
    rates = np.zeros((len(delta), len(radii))) if store_rates else None
    deltas = np.full((len(delta), len(radii), 4), np.nan) if store_deltas else None
    if store_deltas:
        deltas[:, 0] = delta
    reach = np.zeros(len(delta))
    initial = path_derivative(delta, directions, sigma_star)
    derivative, active = initial[:2]
    if parameter_box:
        gammas = delta @ CONSTRAINT_E / (CONSTRAINT_E @ CONSTRAINT_E)
        active &= np.max(np.abs(member_coordinates(delta, gammas)), axis=-1) < PARAMETER_BOX_LIMIT
    if store_rates:
        rates[active, 0] = initial[2][active] if null_gain > 0.0 else radial_rate(derivative[active])
    max_error = 0.0
    for step_index in range(1, len(radii)):
        indices = np.flatnonzero(active)
        if not len(indices):
            break
        step = radii[step_index] - radii[step_index - 1]
        x, ehat, k1 = delta[indices], directions[indices], derivative[indices]
        if steering == "constrained":
            next_delta, next_derivative, accepted = constrained_path_step(
                x, ehat, k1, step, sigma_star, parameter_box=parameter_box)
        else:
            k2, ok2 = path_derivative(x + step * k1 / 2.0, ehat, sigma_star)[:2]
            k3, ok3 = path_derivative(x + step * k2 / 2.0, ehat, sigma_star)[:2]
            k4, ok4 = path_derivative(x + step * k3, ehat, sigma_star)[:2]
            next_delta = x + step * (k1 + 2.0*k2 + 2.0*k3 + k4) / 6.0
            endpoint = path_derivative(next_delta, ehat, sigma_star)
            next_derivative, ok_end = endpoint[:2]
            accepted = ok2 & ok3 & ok4 & ok_end
        active[indices[~accepted]] = False
        kept = indices[accepted]
        delta[kept] = next_delta[accepted]
        if store_deltas:
            deltas[kept, step_index] = delta[kept]
        derivative[kept] = next_derivative[accepted]
        if store_rates:
            rates[kept, step_index] = (endpoint[2][accepted] if null_gain > 0.0
                                       else radial_rate(next_derivative[accepted]))
        reach[kept] = radii[step_index]
        if len(kept):
            residual = cmg.H(delta[kept]) - initial_h[kept] - radii[step_index]*directions[kept]
            max_error = max(max_error, float(np.max(np.linalg.norm(residual, axis=-1))))
    return PathProfiles(radii, rates.reshape(shape + (len(radii),)) if store_rates else None,
                        reach.reshape(shape), max_error,
                        deltas.reshape(shape + (len(radii), 4)) if store_deltas else None)


def robust_reach(delta0, directions, psi_deg=PSI_DEG, sigma_star=SIGMA_STAR,
                 steering="mp", null_gain=0.0, parameter_box=False):
    """Return min 19-ray reach (...) [h0] from gimbals (...,4) [rad], rays (...,3) [1].

    psi_deg [deg] and sigma_star [h0/rad] are explicit. Coincident rays at
    psi=0 are evaluated once, with exactly the same minimum.
    null_gain [rad/s per unit D-gradient] is optional and MP-only.
    parameter_box [bool] optionally enforces the constrained member box.
    """
    rays = cone_directions(directions, psi_deg)
    if psi_deg == 0.0:
        rays = rays[..., :1, :]
    return np.min(trace_paths(np.asarray(delta0)[..., None, :], rays,
                              sigma_star, store_rates=False, steering=steering,
                              null_gain=null_gain, parameter_box=parameter_box).r_reach, axis=-1)


def compute_reach_map(axes, gammas, psi_deg=PSI_DEG, sigma_star=SIGMA_STAR,
                      steering="mp", null_gain=0.0, parameter_box=False):
    """Return ReachMap for axes (n,3) [1], gammas (ng,) [rad], cone [deg], margin [h0/rad].

    The map's best gamma maximizes robust radius; R separately minimizes
    total time for each angle. Strata always use the default (10 deg, 0.2)
    delta=0 MP map so sensitivities and steering comparisons keep the same
    population and sampling. steering='constrained' traces the constrained law.
    null_gain [rad/s per unit D-gradient] enables MP gradient-null paths,
    while strata continue to use the original MP map without null motion.
    parameter_box [bool] optionally enforces the box in center/cone paths.
    """
    axes, gammas = np.asarray(axes), np.asarray(gammas)
    zero = int(np.flatnonzero(gammas == 0.0)[0])
    directions, inertia = momentum_directions(axes)
    center = trace_paths(family(gammas)[None, :, :], directions[:, None, :], sigma_star,
                         steering=steering, null_gain=null_gain, parameter_box=parameter_box)
    robust = center.r_reach.copy()
    if psi_deg != 0.0:
        rays = cone_directions(directions, psi_deg)[:, None, 1:, :]
        outer = trace_paths(family(gammas)[None, :, None, :], rays,
                            sigma_star, store_rates=False, steering=steering, null_gain=null_gain,
                            parameter_box=parameter_box)
        robust = np.minimum(robust, np.min(outer.r_reach, axis=-1))
        center.max_momentum_error = max(center.max_momentum_error, outer.max_momentum_error)
    baseline = (robust[:, zero] if steering == "mp" and null_gain == 0.0
                and (psi_deg, sigma_star) == (PSI_DEG, SIGMA_STAR)
                else robust_reach(np.zeros(4), directions, PSI_DEG, SIGMA_STAR))
    strata = np.where(baseline < STRATUM_RADIUS, "b", "o")
    return ReachMap(axes, gammas, directions, inertia, center, robust,
                    baseline, strata, psi_deg, sigma_star)


@dataclass
class Reference:
    """Acceleration tables: t [s], phase [rad], radius [h0]; duration [s], inertia [kg m2]."""

    t_acc: np.ndarray
    phase_acc: np.ndarray
    radii: np.ndarray
    inertia: float
    theta: float
    duration: float
    peak: float

    def evaluate(self, times):
        """Map maneuver times (...) [s] to (...,3): phase [rad], speed [rad/s], alpha [rad/s2].

        Assumption: table-consistent cubic Hermite phase interpolation resolves
        the DR-grid inverse t(r). Its derivatives give mutually consistent
        speed and acceleration, and preserve both quadrature phase endpoints.
        Coast and time-reversed deceleration end at exactly theta and zero rate.
        """
        times = np.asarray(times, float)
        t_peak = self.t_acc[-1]
        decel = times > self.duration - t_peak
        local = np.clip(np.where(decel, self.duration - times, times), 0.0, t_peak)
        index = np.clip(np.searchsorted(self.t_acc, local, side="right") - 1,
                        0, len(self.t_acc) - 2)
        step = self.t_acc[index + 1] - self.t_acc[index]
        x = (local - self.t_acc[index]) / step
        p0, p1 = self.phase_acc[index], self.phase_acc[index + 1]
        v0, v1 = self.radii[index] * H0/self.inertia, self.radii[index+1] * H0/self.inertia
        # Hermite coefficients use endpoint phase and radial speed, without
        # independently interpolating an inconsistent attitude reference.
        c2 = 3.0*(p1-p0) - step*(2.0*v0+v1)
        c3 = 2.0*(p0-p1) + step*(v0+v1)
        phase = p0 + x*(step*v0 + x*(c2+x*c3))
        speed = v0 + x*(2.0*c2+3.0*x*c3)/step
        alpha = (2.0*c2+6.0*x*c3)/step**2
        phase = np.where(decel, self.theta-phase, phase)
        alpha = np.where(decel, -alpha, alpha)
        coast = (times >= t_peak) & (times <= self.duration-t_peak)
        peak_speed = self.peak * H0/self.inertia
        phase = np.where(coast, self.phase_acc[-1] + (times-t_peak)*peak_speed, phase)
        speed = np.where(coast, peak_speed, speed)
        alpha = np.where(coast, 0.0, alpha)
        ended, waiting = times >= self.duration, times < 0.0
        return np.stack((np.where(ended, self.theta, np.where(waiting, 0.0, phase)),
                         np.where(ended | waiting, 0.0, speed),
                         np.where(ended | waiting, 0.0, alpha)), axis=-1)


def plan_reference(radii, rdot_max, inertia, theta, r_cap, eta=ETA):
    """Return Reference for radii [h0], rates [h0/s], inertia [kg m2], theta [rad].

    r_cap [h0] is already the requested usable cap; eta [1] scales acceleration.
    Operational callers must apply KAPPA before calling. V6 supplies the legacy
    unshrunk cap and eta=1 to test the original minimum-time definition.
    """
    rates = eta * np.asarray(rdot_max)
    duration, peak = minimum_time(radii, rates, inertia, theta, r_cap)
    if not np.isfinite(duration):
        raise ValueError("No feasible positive radial peak for this plan.")
    stop = int(np.searchsorted(radii, peak)) + 1
    t_acc, phase_acc = acceleration_integrals(radii[:stop], rates[:stop], inertia)
    return Reference(t_acc, phase_acc, np.asarray(radii[:stop]), float(inertia),
                     float(theta), float(duration), float(peak))


@dataclass
class Plan:
    """One axis/angle plan: axis [1], theta/gamma [rad], caps [h0], timing [s]."""

    axis_index: int
    axis: np.ndarray
    theta: float
    name: str
    gamma: float
    robust_radius: float
    raw_cap: float
    r_cap: float
    reconfiguration_time: float
    reference: Reference
    stratum: str
    axis_weight: float

    @property
    def total_time(self):
        """Return planned maneuver plus reconfiguration duration [s], no settling tail."""
        return self.reconfiguration_time + self.reference.duration


def select_targets(reach_map, per_stratum=TARGETS_PER_STRATUM):
    """Return selected indices [int] and axis weights [1] for a ReachMap and sample count.

    Sample without replacement, at most per_stratum from each stratum. The
    weight is its A-population fraction divided by its selected axis count.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    selected, weights = [], []
    for label in ("b", "o"):
        population = np.flatnonzero(reach_map.strata == label)
        count = min(per_stratum, len(population))
        if count:
            indices = np.sort(rng.choice(population, count, replace=False))
            selected.extend(indices)
            weights.extend([len(population)/len(reach_map.axes)/count] * count)
    return np.asarray(selected, int), np.asarray(weights)


def make_plans(reach_map, selected, weights, theta_deg=THETA_DEG, candidate_rule="all"):
    """Return Plan list for map, axis indices [int], weights [1], angles [deg].

    All four plans use KAPPA and ETA. R minimizes maneuver plus wrapped gamma
    travel, with zero travel preferred on a tie. The reach-maximizing gamma
    in the A CSV is deliberately independent of this time objective.
    candidate_rule='nearest' restricts R to the nearest momentum-axis pair;
    'all' preserves the original candidate set. Other plans are unchanged.
    """
    if candidate_rule not in ("all", "nearest"):
        raise ValueError(f"Unknown candidate_rule: {candidate_rule}")
    zero = int(np.flatnonzero(reach_map.gammas == 0.0)[0])
    travel = np.abs(cmg.wrap(reach_map.gammas)) / GIMBAL_RATE_MAX
    plans = []
    for axis_index, weight in zip(selected, weights):
        rates = reach_map.center.rdot_max[axis_index]
        reach = reach_map.robust[axis_index]
        if candidate_rule == "nearest":
            direction, _ = momentum_directions(reach_map.axes[axis_index])
            pair = MODE_PAIR_GAMMAS_DEG[int(nearest_axis_pair(direction))]
            difference = np.abs(cmg.wrap(reach_map.gammas[:, None]-np.deg2rad(pair)))
            candidates = np.flatnonzero(np.any(difference <= MEMBER_GAMMA_ATOL, axis=-1))
            if not np.all(np.any(difference <= MEMBER_GAMMA_ATOL, axis=0)):
                raise ValueError("The reach map must contain both nearest-pair gammas.")
        for theta in np.deg2rad(theta_deg):
            times, _ = minimum_time(reach_map.center.radii, ETA*rates,
                                     reach_map.inertia[axis_index], theta, KAPPA*reach)
            best = int(np.lexsort((travel, times+travel))[0])
            if candidate_rule == "nearest":
                best = int(candidates[np.lexsort((travel[candidates], (times+travel)[candidates]))[0]])
            for name in PLANS:
                gamma_index = best if name == "R" else zero
                raw_cap = min(reach[gamma_index],
                              R0 if name == "B0" else B19_RADIUS if name == "B19" else np.inf)
                cap = KAPPA * raw_cap
                reference = plan_reference(reach_map.center.radii, rates[gamma_index],
                                           reach_map.inertia[axis_index], theta, cap)
                plans.append(Plan(int(axis_index), reach_map.axes[axis_index], float(theta),
                                  name, float(cmg.wrap(reach_map.gammas[gamma_index])),
                                  float(reach[gamma_index]), float(raw_cap), float(cap),
                                  float(travel[gamma_index]), reference,
                                  str(reach_map.strata[axis_index]), float(weight)))
    return plans


def inertia_cases(quick=False):
    """Return case IDs [int], inertia stack (2 or 5,3,3) [kg m2] for quick/full mode."""
    rng = np.random.default_rng(RANDOM_SEED)
    matrices = [J0.copy(), J0 + DELTA_J_GUO]
    for _ in range(3):
        perturbation = rng.standard_normal((3, 3))
        perturbation = (perturbation + perturbation.T) / 2.0
        perturbation *= RANDOM_INERTIA_FRACTION * np.linalg.norm(J0) / np.linalg.norm(perturbation)
        matrices.append(J0 + perturbation)
    count = 2 if quick else 5
    return np.arange(1, count+1), np.array(matrices[:count])


def quaternion_product(left, right):
    """Return scalar-first Hamilton product (...,4) [1] of broadcast quaternions [1]."""
    left, right = np.asarray(left), np.asarray(right)
    scalar = left[..., :1]*right[..., :1] - np.sum(left[..., 1:]*right[..., 1:], axis=-1, keepdims=True)
    vector = (left[..., :1]*right[..., 1:] + right[..., :1]*left[..., 1:]
              + np.cross(left[..., 1:], right[..., 1:]))
    return np.concatenate((scalar, vector), axis=-1)


def quaternion_error(reference, actual):
    """Return q_ref^-1 times q [1] from scalar-first reference/actual quaternions (...,4)."""
    conjugate = np.asarray(reference) * np.array([1.0, -1.0, -1.0, -1.0])
    actual = actual / np.linalg.norm(actual, axis=-1, keepdims=True)
    return quaternion_product(conjugate, actual)


def rotate_to_body(q, vector):
    """Apply passive C(q) to vectors (...,3) [any unit]; q (...,4) is a unit quaternion.

    With this convention C(p times q)=C(q)C(p), so q_ref^-1 times q maps
    reference-frame vectors to the actual body frame, as specified.
    """
    cross = np.cross(q[..., 1:], vector)
    return vector - 2.0*q[..., :1]*cross + 2.0*np.cross(q[..., 1:], cross)


def rotation_quaternion(axes, angles):
    """Return scalar-first quaternions (...,4) [1] for unit axes (...,3), angles (...) [rad]."""
    angles = np.asarray(angles)
    return np.concatenate((np.cos(angles/2.0)[..., None],
                           np.sin(angles/2.0)[..., None] * axes), axis=-1)


def quaternion_angle(q):
    """Return shortest rotation angles (...) [rad] of scalar-first quaternions (...,4) [1]."""
    return 2.0*np.arctan2(np.linalg.norm(q[..., 1:], axis=-1), np.abs(q[..., 0]))


def disturbance(times, mode="guo"):
    """Return guo/zero_mean/off body-fixed torques (...,3) [N m] at absolute times (...) [s]."""
    if mode not in ("guo", "zero_mean", "off"):
        raise ValueError(f"Unknown disturbance_mode: {mode}")
    if mode == "off":
        return np.zeros(np.shape(times)+(3,))
    sine, cosine = np.sin(0.1*np.asarray(times)), np.cos(0.1*np.asarray(times))
    if mode == "zero_mean":
        return np.stack((0.05*cosine, 0.05*sine + 0.03*cosine, 0.03*sine), axis=-1)
    return np.stack((0.05*cosine + 0.01, 0.05*sine + 0.03*cosine,
                     0.03*sine + 0.01), axis=-1)


def dynamics(state, inertias, inverses, gimbal_rates, a, h, external):
    """Return state derivatives for state (n,11)=[q [1], omega [rad/s], delta [rad]].

    inertias/inverses [kg m2 and reciprocal], gimbal_rates [rad/s], Jacobian a
    [h0/rad], physical h [N m s], external [N m] broadcast over n simulations.
    """
    q, omega = state[:, :4], state[:, 4:7]
    angular = (inertias @ omega[..., None])[..., 0] + h
    torque = -H0*(a @ gimbal_rates[..., None])[..., 0]
    omega_dot = (inverses @ (torque + external - np.cross(omega, angular))[..., None])[..., 0]
    pure = np.concatenate((np.zeros((len(state), 1)), omega), axis=-1)
    q_dot = 0.5*quaternion_product(q, pure)
    return np.concatenate((q_dot, omega_dot, gimbal_rates), axis=-1)


@dataclass
class RayTable:
    """Center gimbals (n,nr,4) [rad], signed grid (nr,) [h0], optional rays (n,3) [1].

    Each table has a contiguous accepted interval and NaN padding at either
    end. The interval joins the -ehat and +ehat paths at family(gamma*), r=0.
    Continuous, unwrapped stored angles are interpolated before wrapping errors.
    """

    deltas: np.ndarray
    radii: np.ndarray
    directions: np.ndarray | None = None

    def __post_init__(self):
        """Cache first/last accepted indices [int] from gimbals [rad]; return None."""
        self.deltas = np.asarray(self.deltas, float)
        self.radii = np.asarray(self.radii, float)
        if self.deltas.ndim == 2:
            self.deltas = self.deltas[None, ...]
        valid = np.all(np.isfinite(self.deltas), axis=-1)
        if np.any(~np.any(valid, axis=-1)):
            raise ValueError("A ray table must contain its initial gimbals.")
        self.first = np.argmax(valid, axis=-1)
        self.last = len(self.radii) - 1 - np.argmax(valid[:, ::-1], axis=-1)


def interpolate_ray(radius, ray_table):
    """Return center gimbals (...,n,4) [rad] at signed coordinates (...,n) [h0].

    ray_table is RayTable or (deltas (n,nr,4) [rad], radii (nr,) [h0]);
    each query is clipped to its first/last accepted radii. A single table may
    broadcast to multiple simulations. Stored angular branches stay continuous.
    """
    table = ray_table if isinstance(ray_table, RayTable) else RayTable(*ray_table)
    radius = np.clip(radius, table.radii[table.first], table.radii[table.last])
    lower = np.minimum(np.maximum(np.searchsorted(table.radii, radius, side="right") - 1, table.first),
                       table.last)
    upper = np.minimum(lower + 1, table.last)
    width = table.radii[upper] - table.radii[lower]
    fraction = np.divide(radius-table.radii[lower], width,
                         out=np.zeros_like(radius), where=width > 0.0)
    row = np.arange(len(table.deltas))
    start, end = table.deltas[row, lower], table.deltas[row, upper]
    return start + fraction[..., None]*(end-start)


def determinant_gradient(delta, a=None, gram=None):
    """Return analytic d det(A A.T)/d delta (...,4) [normalized D/rad].

    Inputs: gimbals (...,4) [rad], optional A (...,3,4) [h0/rad] and
    Gram matrix (...,3,3). Since d A_j/d delta_j = -h_j, the derivative
    is -2 h_j.T adj(A A.T) A_j. Cofactors also work at singular states.
    """
    a = cmg.jacobian(delta) if a is None else a
    gram = a @ a.swapaxes(-1, -2) if gram is None else gram
    adjugate = np.stack((np.cross(gram[..., 1, :], gram[..., 2, :]),
                         np.cross(gram[..., 2, :], gram[..., 0, :]),
                         np.cross(gram[..., 0, :], gram[..., 1, :])), axis=-1)
    return -2.0*np.sum(cmg.momenta(delta)*(adjugate @ a), axis=-2)


def null_option(null, name, default=None):
    """Read a named setting [mode, gain or ray table units] from dict/object; return value."""
    return null.get(name, default) if isinstance(null, dict) else getattr(null, name, default)


def null_motion(delta, null, a=None, gram=None, directions=None):
    """Return MP-projected null rates (...,4) [rad/s] for gimbals [rad] and settings.

    mode='ray' uses gain [1/s], a two-sided ray_table and signed ehat.H;
    directions (...,3) [1] are nominal momentum rays (or table metadata).
    'gradient'
    uses gain [rad/s per unit D-gradient]. A and gram may be reused from
    steering. Assumption: if the inverse is undefined, the SVD MP projection
    extends the formula to that exactly singular state without SR damping.
    """
    a = cmg.jacobian(delta) if a is None else a
    transpose = a.swapaxes(-1, -2)
    gram = a @ transpose if gram is None else gram
    mode, gain = null_option(null, "mode"), float(null_option(null, "gain"))
    if mode == "ray":
        table = null_option(null, "ray_table")
        if directions is None:
            directions = getattr(table, "directions", None)
        if directions is None:
            raise ValueError("Ray null motion requires nominal momentum directions.")
        coordinate = np.sum(cmg.H(delta)*directions, axis=-1)
        center = interpolate_ray(coordinate, table)
        drive = cmg.wrap(center-delta)
    elif mode == "gradient":
        drive = determinant_gradient(delta, a, gram)
    else:
        raise ValueError(f"Unknown null mode: {mode}")
    try:
        dual = np.linalg.solve(gram, (a @ drive[..., None]))
        projected = drive - (transpose @ dual)[..., 0]
    except np.linalg.LinAlgError:
        projected = drive - (np.linalg.pinv(a) @ (a @ drive[..., None]))[..., 0]
    return gain*projected


def combine_null_rates(torque_rates, null_rates):
    """Return combined rates (...,4) [rad/s] and maximal null scale (...) [0,1].

    Inputs are already limited torque rates and unscaled null rates [rad/s].
    Component bounds allocate only remaining headroom; torque is unchanged.
    """
    headroom = GIMBAL_RATE_MAX - np.sign(null_rates)*torque_rates
    bounds = np.divide(headroom, np.abs(null_rates), out=np.full_like(null_rates, np.inf),
                       where=null_rates != 0.0)
    scale = np.clip(np.min(bounds, axis=-1), 0.0, 1.0)
    return torque_rates + scale[..., None]*null_rates, scale


def ray_diagnostics(delta, ray_table, directions):
    """Return deviation [rad], radius [h0], direction angle [deg] from gimbals (...,n,4).

    ray_table stores two-sided paths at signed ehat.H; directions (n,3) are
    nominal unit momentum rays. The returned radius remains ||H|| for bins.
    Assumption: angle is undefined at numerically zero H and
    is returned as NaN there, rather than assigning an arbitrary direction.
    """
    momentum = cmg.H(delta)
    radius = np.linalg.norm(momentum, axis=-1)
    center = interpolate_ray(np.sum(momentum*directions, axis=-1), ray_table)
    deviation = np.linalg.norm(cmg.wrap(delta-center), axis=-1)
    angle = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(momentum, directions), axis=-1),
                                 np.sum(momentum*directions, axis=-1)))
    angle = np.where(radius > H_DIRECTION_ZERO_TOL, angle, np.nan)
    return deviation, radius, angle


def closed_loop_rhs(state, times, reference, axes, inertias, inverses, with_disturbance=True,
                    null=None, steering="mp", disturbance_mode="guo"):
    """Return state derivatives and diagnostics for one continuous controller evaluation.

    state (n,11)=[q,omega,delta] [1,rad/s,rad], absolute times (n,) [s],
    reference (n,3)=[phase,speed,alpha] [rad,rad/s,rad/s2], axes [1], J/J^-1
    [kg m2/reciprocal]. Diagnostics columns: sigma [h0/rad], torque error [N m],
    gimbal rate [rad/s], saturation [bool as 0/1], ||H|| [h0], tracking [rad].
    Optional null settings append scale [1] and nonzero-null flag [0/1].
    Constrained steering appends sigma_c [h0/rad] as column 6 and forbids null
    motion. The six original diagnostics and MP arithmetic are unchanged.
    """
    if steering not in ("mp", "constrained"):
        raise ValueError(f"Unknown steering: {steering}")
    if steering == "constrained" and null is not None:
        raise ValueError("Constrained steering does not allow null motion.")
    q, omega, delta = state[:, :4], state[:, 4:7], state[:, 7:]
    q_ref = rotation_quaternion(axes, reference[:, 0])
    error = quaternion_error(q_ref, q)
    omega_ref = rotate_to_body(error, axes*reference[:, 1, None])
    alpha_ref = rotate_to_body(error, axes*reference[:, 2, None])
    a, h = cmg.jacobian(delta), H0*cmg.H(delta)
    # sign(0)=+1 selects one of the equally short half-turn errors.
    signed_vector = error[:, 1:] * np.where(error[:, :1] >= 0.0, 1.0, -1.0)
    command = (-2.0*WN**2*(signed_vector @ J0.T)
               - 2.0*XI*WN*((omega-omega_ref) @ J0.T)
               + alpha_ref @ J0.T + np.cross(omega, omega @ J0.T + h))
    transpose = a.swapaxes(-1, -2)
    gram = a @ transpose
    if steering == "constrained":
        matrix = a @ CONSTRAINT_T
        matrix_t = matrix.swapaxes(-1, -2)
        damping = LAMBDA0 * np.exp(-MU*np.maximum(np.linalg.det(matrix @ matrix_t), 0.0))
        reduced = np.linalg.solve(matrix_t @ matrix + damping[:, None, None]*np.eye(3),
                                  matrix_t @ (command[..., None]/H0))
        rates = -(CONSTRAINT_T @ reduced)[..., 0]
    else:
        damping = LAMBDA0 * np.exp(-MU*np.maximum(np.linalg.det(gram), 0.0))
        dual = np.linalg.solve(gram + damping[:, None, None]*np.eye(3), command[..., None]/H0)
        rates = -(transpose @ dual)[..., 0]
    demand = np.max(np.abs(rates), axis=-1)
    rates *= np.minimum(1.0, GIMBAL_RATE_MAX/np.maximum(demand, np.finfo(float).tiny))[:, None]
    if null is not None:
        directions = momentum_directions(axes)[0] if null_option(null, "mode") == "ray" else None
        null_rates = null_motion(delta, null, a, gram, directions)
        rates, null_scale = combine_null_rates(rates, null_rates)
    external = disturbance(times, disturbance_mode) if with_disturbance else np.zeros((len(state), 3))
    derivative = dynamics(state, inertias, inverses, rates, a, h, external)
    actual = -H0*(a @ rates[..., None])[..., 0]
    diagnostics = np.column_stack((np.sqrt(np.maximum(np.linalg.eigvalsh(gram)[:, 0], 0.0)),
                                   np.linalg.norm(actual-command, axis=-1),
                                   np.max(np.abs(rates), axis=-1), demand > GIMBAL_RATE_MAX,
                                   np.linalg.norm(h, axis=-1)/H0, quaternion_angle(error)))
    if null is not None:
        diagnostics[:, 3] = ((demand > GIMBAL_RATE_MAX)
                             | ((null_scale < 1.0) & np.any(null_rates != 0.0, axis=-1)))
        diagnostics = np.column_stack((diagnostics, null_scale,
                                       np.any(null_rates != 0.0, axis=-1)))
    if steering == "constrained":
        diagnostics = np.column_stack((diagnostics, constrained_margin(matrix)))
    return derivative, diagnostics


def _reconfigure_segments(state, inertias, segments, with_disturbance, time_offsets,
                          disturbance_mode):
    """Open-loop RK4 over segments: return state, largest torque [N m], and largest |H| [h0]."""
    n = len(state)
    if len(segments) != n:
        raise ValueError(f"reconfiguration_segments must have {n} rows.")
    count = max((len(row) for row in segments), default=0)
    rates = np.zeros((count, n, 4))
    durations = np.zeros((count, n))
    for i, row in enumerate(segments):
        for j, (direction, duration) in enumerate(row):
            direction, duration = np.asarray(direction, float), np.asarray(duration, float)
            if direction.shape != (4,) or not np.all(np.abs(direction) == 1.0):
                raise ValueError("Segment directions must have shape (4,) and components +/-1.")
            if duration.shape != () or not np.isfinite(duration) or duration < 0.0:
                raise ValueError("Segment durations must be finite nonnegative scalars [s].")
            rates[j, i], durations[j, i] = direction, duration
    inverses = np.linalg.inv(inertias)
    elapsed = np.zeros(n)
    maximum_torque = np.zeros(n)
    maximum_H = np.linalg.norm(cmg.H(state[:, 7:]), axis=-1)

    def rhs(value, times, velocity):
        """Record the actual H at each RK stage without calling the controller."""
        nonlocal maximum_H
        a, momentum = cmg.jacobian(value[:, 7:]), cmg.H(value[:, 7:])
        maximum_H = np.maximum(maximum_H, np.linalg.norm(momentum, axis=-1))
        absolute = elapsed+times
        if time_offsets is not None:
            absolute = absolute+time_offsets
        external = (disturbance(absolute, disturbance_mode) if with_disturbance
                    else np.zeros((n, 3)))
        derivative = dynamics(value, inertias, inverses, velocity, a, H0*momentum, external)
        torque = np.linalg.norm(H0*(a @ velocity[..., None])[..., 0], axis=-1)
        return derivative, torque

    for velocity, duration in zip(rates, durations):
        for index in range(int(np.ceil(np.max(duration)/DT))):
            t = np.minimum(index*DT, duration)
            step = np.minimum(DT, np.maximum(duration-t, 0.0))
            h = step[:, None]
            k1, m1 = rhs(state, t, velocity)
            k2, m2 = rhs(state+h*k1/2.0, t+step/2.0, velocity)
            k3, m3 = rhs(state+h*k2/2.0, t+step/2.0, velocity)
            k4, m4 = rhs(state+h*k3, t+step, velocity)
            state += h*(k1+2.0*k2+2.0*k3+k4)/6.0
            state[:, :4] /= np.linalg.norm(state[:, :4], axis=-1, keepdims=True)
            maximum_torque = np.maximum(maximum_torque,
                np.where(step > 0.0, np.maximum.reduce([m1, m2, m3, m4]), 0.0))
            maximum_H = np.maximum(maximum_H, np.linalg.norm(cmg.H(state[:, 7:]), axis=-1))
        elapsed += duration
    return state, maximum_torque, maximum_H


def reconfigure(gammas, inertias, with_disturbance=True, initial_states=None,
                reconfiguration_deltas=None, time_offsets=None, disturbance_mode="guo",
                reconfiguration_segments=None):
    """Return states (n,11) and max CMG torque (n,) [N m] after e-direction travel.

    Inputs: wrapped gammas (n,) [rad], inertias (n,3,3) [kg m2]. RK4 uses DT
    [s], shortening only the last step to end each reconfiguration exactly.
    Controller is off; disturbances, if enabled, use absolute time from zero.
    Optional initial_states (n,11) replace the identity/zero state; optional
    reconfiguration_deltas (n,) [rad] replace gammas as signed e-direction
    travel. time_offsets (n,) [s] shift only the external-torque clock.
    disturbance_mode='zero_mean' removes the two constant terms; 'off'
    disables forcing. with_disturbance=False overrides every mode.
    reconfiguration_segments optionally supplies one list of (direction (4,),
    duration [s]) per row; each direction component is +/-1 rad/s. It excludes
    reconfiguration_deltas, overrides gamma travel, and shortens each segment's
    last RK4 step. Only this opt-in form returns a third array, max |H| [h0],
    sampled at the initial state, all RK stages and accepted endpoints.
    """
    gammas, inertias = np.asarray(gammas), np.asarray(inertias)
    if reconfiguration_segments is not None and reconfiguration_deltas is not None:
        raise ValueError("reconfiguration_segments and reconfiguration_deltas are mutually exclusive.")
    if disturbance_mode not in ("guo", "zero_mean", "off"):
        raise ValueError(f"Unknown disturbance_mode: {disturbance_mode}")
    for name, value, shape in (("initial_states", initial_states, (len(gammas), 11)),
                                ("reconfiguration_deltas", reconfiguration_deltas, gammas.shape),
                                ("time_offsets", time_offsets, gammas.shape)):
        if value is not None and (np.shape(value) != shape or not np.all(np.isfinite(value))):
            raise ValueError(f"{name} must be finite with shape {shape}.")
    if reconfiguration_deltas is not None:
        gammas = np.asarray(reconfiguration_deltas, float)
    if time_offsets is not None:
        time_offsets = np.asarray(time_offsets, float)
    state = np.zeros((len(gammas), 11))
    state[:, 0] = 1.0
    if initial_states is not None:
        state = np.array(initial_states, dtype=float, copy=True)
    if reconfiguration_segments is not None:
        return _reconfigure_segments(state, inertias, reconfiguration_segments,
                                      with_disturbance, time_offsets, disturbance_mode)
    rates = family(np.sign(gammas)*GIMBAL_RATE_MAX)
    duration = np.abs(gammas)/GIMBAL_RATE_MAX
    inverses = np.linalg.inv(inertias)
    maximum = np.zeros(len(gammas))

    def rhs(value, times):
        """Map reconfiguration state [1,rad/s,rad], absolute time [s] to derivatives and torque [N m]."""
        a, h = cmg.jacobian(value[:, 7:]), H0*cmg.H(value[:, 7:])
        if time_offsets is not None:
            times = times+time_offsets
        external = (disturbance(times, disturbance_mode) if with_disturbance
                    else np.zeros((len(value), 3)))
        derivative = dynamics(value, inertias, inverses, rates, a, h, external)
        torque = np.linalg.norm(H0*(a @ rates[..., None])[..., 0], axis=-1)
        return derivative, torque

    for index in range(int(np.ceil(np.max(duration)/DT))):
        t = np.minimum(index*DT, duration)
        step = np.minimum(DT, np.maximum(duration-t, 0.0))
        h = step[:, None]
        k1, m1 = rhs(state, t)
        k2, m2 = rhs(state+h*k1/2.0, t+step/2.0)
        k3, m3 = rhs(state+h*k2/2.0, t+step/2.0)
        k4, m4 = rhs(state+h*k3, t+step)
        state += h*(k1+2.0*k2+2.0*k3+k4)/6.0
        state[:, :4] /= np.linalg.norm(state[:, :4], axis=-1, keepdims=True)
        maximum = np.maximum(maximum, np.where(step > 0.0, np.maximum.reduce([m1, m2, m3, m4]), 0.0))
    return state, maximum


@dataclass
class SimulationBatch:
    """Simulation rows [CSV units], final states [1,rad/s,rad], example history [s,deg,h0/rad,h0]."""

    rows: list
    final_state: np.ndarray
    history: dict


def simulate_batch(plans, case_ids, inertias, with_disturbance=True, record_example=False,
                   null=None, ray_table=None, steering="mp", measure_diagnostics=False,
                   box_diagnostics=False, initial_states=None, reconfiguration_deltas=None,
                   time_offsets=None, disturbance_mode="guo", reconfiguration_segments=None,
                   full_history=False, history_row=0):
    """Simulate every Plan x inertia case in one RK4 array; return SimulationBatch.

    Inputs: Plan list, IDs (nc,) [int], inertias (nc,3,3) [kg m2], disturbance
    and history flags [bool]. DT [s] is fixed except final endpoint truncation.
    Separate batched reconfiguration clocks avoid stepping across its switch;
    maneuver clocks start together, while disturbances retain absolute time.
    Success metrics include the full maneuver and the 30 s settling tail, but
    exclude reconfiguration. Settling is checked at RK stages and endpoints;
    reported settling times are conservative sampled endpoints (resolution DT).
    null=None preserves the original path. Optional ray_table=(deltas, radii)
    follows Plan x case order and enables identical ray diagnostics even with
    null off. Ray feedback supplies this table implicitly. Time fractions use
    the whole maneuver plus tail; indicators use RK4-weighted quadrature.
    steering='constrained' appends margin, invariant drift and first fold
    time [absolute s] diagnostics, referenced after open-loop reconfiguration.
    measure_diagnostics=True also enables end-return/time-below-margin for MP
    and torque-error history [N m], without changing its steering or old columns.
    box_diagnostics=True records constrained max_member_coordinate [rad] at
    all RK stages and the final endpoint, excluding reconfiguration. It does
    not stop or modify the controller at a box exit; MP ignores this flag.
    Optional states (n,11), signed e-travel (n,) [rad], and absolute starting
    times (n,) [s] follow Plan x case order, n=len(plans)*len(case_ids).
    The caller resets q to identity when changing the attitude reference.
    Unspecified travel still uses plan.gamma, even with initial_states.
    T_settle/end_time remain relative to this reconfiguration's start;
    forcing, history times and t_fold use the shifted absolute clock.
    Optional reconfiguration_segments follows the same Plan x case row order.
    It excludes reconfiguration_deltas, sets travel to the sum of durations,
    and adds max_reconfiguration_H [h0] to each row. None preserves old columns.
    With both full_history and record_example, history_row also gets the state at RK stage 1,
    the actual gimbal rates, det(AA^T), the torque error, and the end points of the reconfiguration lines.
    Reconfiguration points use absolute time [s] and angles [rad]. The default history fields are unchanged.
    """
    if steering not in ("mp", "constrained"):
        raise ValueError(f"Unknown steering: {steering}")
    constrained = steering == "constrained"
    if constrained and null is not None:
        raise ValueError("Constrained steering does not allow null motion.")
    # Keep the original MP call signature for existing diagnostic wrappers.
    steering_options = {"steering": steering} if constrained else {}
    if disturbance_mode != "guo":
        steering_options["disturbance_mode"] = disturbance_mode
    extended_diagnostics = measure_diagnostics or constrained
    case_ids, inertias = np.asarray(case_ids), np.asarray(inertias)
    plan_index = np.repeat(np.arange(len(plans)), len(case_ids))
    cases = np.tile(case_ids, len(plans))
    matrices = np.tile(inertias, (len(plans), 1, 1))
    inverses = np.linalg.inv(matrices)
    axes = np.array([plan.axis for plan in plans])[plan_index]
    gammas = np.array([plan.gamma for plan in plans])[plan_index]
    offsets = np.array([plan.reconfiguration_time for plan in plans])[plan_index]
    durations = np.array([plan.reference.duration for plan in plans])[plan_index]
    stops = durations + SETTLING_TAIL
    theta = np.array([plan.theta for plan in plans])[plan_index]
    target = rotation_quaternion(axes, theta)
    reconfiguration_options = {name: value for name, value in (
        ("initial_states", initial_states), ("reconfiguration_deltas", reconfiguration_deltas),
        ("time_offsets", time_offsets), ("reconfiguration_segments", reconfiguration_segments))
        if value is not None}
    if disturbance_mode != "guo":
        reconfiguration_options["disturbance_mode"] = disturbance_mode
    reconfigured = reconfigure(gammas, matrices, with_disturbance, **reconfiguration_options)
    state, reconfig_torque = reconfigured[:2]
    if reconfiguration_deltas is not None:
        offsets = np.abs(np.asarray(reconfiguration_deltas, float))/GIMBAL_RATE_MAX
    if reconfiguration_segments is not None:
        offsets = np.array([sum(duration for _, duration in row) for row in reconfiguration_segments], float)
        reconfig_H = reconfigured[2]
    if time_offsets is not None:
        time_offsets = np.asarray(time_offsets, float)
    n = len(state)
    if record_example and (not isinstance(history_row, (int, np.integer))
                           or not 0 <= history_row < n):
        raise ValueError(f"history_row must be an integer in [0, {n}).")
    record_full = record_example and full_history
    if constrained and box_diagnostics:
        max_member_coordinate = np.max(np.abs(member_coordinates(state[:, 7:], gammas)), axis=-1)
    if constrained:
        constraint_initial = state[:, 7:] @ CONSTRAINT_E
        constraint_drift = np.zeros(n)
        min_sigma_c = np.full(n, np.inf)
        time_below_constrained_margin = np.zeros(n)
        fold_time = np.full(n, np.nan)
    if null is not None:
        null = dict(mode=null_option(null, "mode"), gain=null_option(null, "gain"),
                    ray_table=null_option(null, "ray_table"))
        if null["mode"] == "ray":
            if not isinstance(null["ray_table"], RayTable):
                null["ray_table"] = RayTable(*null["ray_table"])
            if ray_table is None:
                ray_table = null["ray_table"]
    if ray_table is not None and not isinstance(ray_table, RayTable):
        ray_table = RayTable(*ray_table)
    measure_feedback = null is not None or ray_table is not None or extended_diagnostics
    if measure_feedback:
        min_sigma_time = np.zeros(n)
        time_below_margin = np.zeros(n)
        null_limited_time = np.zeros(n)
    if ray_table is not None:
        directions, _ = momentum_directions(axes)
        max_ray_deviation = np.zeros(n)
        hdir_max = np.full((n, len(MOMENTUM_BINS)-1), -np.inf)
    step_count = int(np.ceil(np.max(stops)/DT))
    sample_times = np.arange(2*step_count+1) * (DT/2.0)
    # One reference table per plan (not per inertia case), all simulations
    # still share a single vectorized dynamics/steering call at each RK stage.
    references = np.stack([plan.reference.evaluate(sample_times) for plan in plans], axis=1)
    min_sigma = np.full(n, np.inf)
    maxima = np.zeros((n, 6))
    saturation_time = np.zeros(n)
    settle = np.full(n, np.nan)
    tolerance = np.deg2rad(SETTLING_ERROR_DEG)
    history = {key: [] for key in ("t", "error_deg", "tracking_deg", "sigma", "momentum")}
    if ray_table is not None:
        history["dev_ray_rad"] = []
    if extended_diagnostics or record_full:
        history["torque_error"] = []
    if constrained:
        history["sigma_c"] = []
    if record_full:
        for key in ("omega", "H", "delta", "delta_dot", "det_AAT"):
            history[key] = []
        start_delta = (np.zeros(4) if initial_states is None
                       else np.array(initial_states[history_row, 7:], dtype=float, copy=True))
        clock = 0.0 if time_offsets is None else float(time_offsets[history_row])
        points = [np.r_[clock, start_delta]]
        if reconfiguration_segments is None:
            travel = (gammas[history_row] if reconfiguration_deltas is None
                      else reconfiguration_deltas[history_row])
            segments = [(family(np.sign(travel)*GIMBAL_RATE_MAX), abs(travel)/GIMBAL_RATE_MAX)]
        else:
            segments = reconfiguration_segments[history_row]
        for velocity, duration in segments:
            start_delta = start_delta + np.asarray(velocity)*duration
            clock += duration
            points.append(np.r_[clock, start_delta])
        # Assumption: intermediate points are on the prescribed straight line; the last point is the integrated end point.
        if len(points) > 1:
            points[-1][1:] = state[history_row, 7:]
        history["reconfiguration"] = points

    def append_full_history(value, derivative):
        """Copy the state at the sample time and the actual rates of RK stage 1 (rad, rad/s, h0)."""
        delta = value[7:]
        a = cmg.jacobian(delta)
        history["omega"].append(value[4:7].copy())
        history["H"].append(cmg.H(delta))
        history["delta"].append(delta.copy())
        history["delta_dot"].append(derivative[7:].copy())
        history["det_AAT"].append(float(np.linalg.det(a @ a.T)))
    progress = time.perf_counter()
    for index in range(step_count):
        local = np.minimum(index*DT, stops)
        step = np.minimum(DT, np.maximum(stops-local, 0.0))
        active, h = step > 0.0, step[:, None]
        ref1, ref2, ref4 = (references[2*index+k, plan_index] for k in (0, 1, 2))
        t = offsets + local
        absolute_t = t if time_offsets is None else t+time_offsets
        k1, m1 = closed_loop_rhs(state, absolute_t, ref1, axes, matrices, inverses, with_disturbance, null,
                                 **steering_options)
        if record_full and active[history_row] and index % HISTORY_STRIDE == 0:
            append_full_history(state[history_row], k1[history_row])
        s2 = state+h*k1/2.0
        k2, m2 = closed_loop_rhs(s2, absolute_t+step/2.0, ref2, axes, matrices, inverses, with_disturbance, null,
                                 **steering_options)
        s3 = state+h*k2/2.0
        k3, m3 = closed_loop_rhs(s3, absolute_t+step/2.0, ref2, axes, matrices, inverses, with_disturbance, null,
                                 **steering_options)
        s4 = state+h*k3
        k4, m4 = closed_loop_rhs(s4, absolute_t+step, ref4, axes, matrices, inverses, with_disturbance, null,
                                 **steering_options)
        if constrained and box_diagnostics:
            stage_delta = np.stack([value[:, 7:] for value in (state, s2, s3, s4)])
            stage_max = np.max(np.abs(member_coordinates(stage_delta, gammas)), axis=(0, 2))
            max_member_coordinate[active] = np.maximum(max_member_coordinate[active], stage_max[active])
        if constrained:
            sigma_c_stages = np.stack([m[:, 6] for m in (m1, m2, m3, m4)])
            min_sigma_c[active] = np.minimum(min_sigma_c[active],
                                             np.min(sigma_c_stages, axis=0)[active])
            time_below_constrained_margin += step*(RK_STAGE_WEIGHTS @ (sigma_c_stages < SIGMA_STAR))
            stage_drift = np.stack([np.abs(value[:, 7:] @ CONSTRAINT_E-constraint_initial)
                                    for value in (state, s2, s3, s4)])
            constraint_drift[active] = np.maximum(constraint_drift[active],
                                                   np.max(stage_drift, axis=0)[active])
            below_fold = sigma_c_stages < SIGMA_FAIL
            first_fold = active & np.isnan(fold_time) & np.any(below_fold, axis=0)
            first_fraction = RK_STAGE_FRACTIONS[np.argmax(below_fold, axis=0)]
            fold_time[first_fold] = (absolute_t+first_fraction*step)[first_fold]
        if measure_feedback:
            sigma_stages = np.stack([m[:, 0] for m in (m1, m2, m3, m4)])
            minimum_stage = np.argmin(sigma_stages, axis=0)
            new_minimum = active & (np.min(sigma_stages, axis=0) < min_sigma)
            stage_fraction = RK_STAGE_FRACTIONS[minimum_stage]
            min_sigma_time[new_minimum] = (local+stage_fraction*step)[new_minimum]
            time_below_margin += step*(RK_STAGE_WEIGHTS @ (sigma_stages < SIGMA_STAR))
            if null is not None:
                limited = np.stack([(m[:, 6] < 1.0) & (m[:, 7] != 0.0)
                                    for m in (m1, m2, m3, m4)])
                null_limited_time += step*(RK_STAGE_WEIGHTS @ limited)
        if ray_table is not None:
            stage_delta = np.stack([value[:, 7:] for value in (state, s2, s3, s4)])
            deviation, radius, angle = ray_diagnostics(stage_delta, ray_table, directions)
            max_ray_deviation[active] = np.maximum(max_ray_deviation[active],
                                                   np.max(deviation, axis=0)[active])
            for bin_index, (lower, upper) in enumerate(zip(MOMENTUM_BINS[:-1], MOMENTUM_BINS[1:])):
                in_bin = (radius >= lower) & (radius < upper) & np.isfinite(angle) & active
                hdir_max[:, bin_index] = np.maximum(hdir_max[:, bin_index],
                                                    np.max(np.where(in_bin, angle, -np.inf), axis=0))
        # A violation at either midpoint approximation invalidates that
        # sampled interval; no early termination hides subsequent excursions.
        stage_errors = [quaternion_angle(quaternion_error(target, value[:, :4]))
                        for value in (state, s2, s3, s4)]
        bad = np.maximum.reduce(stage_errors) > tolerance
        settle[active & bad] = np.nan
        state += h*(k1+2.0*k2+2.0*k3+k4)/6.0
        state[:, :4] /= np.linalg.norm(state[:, :4], axis=-1, keepdims=True)
        target_error = quaternion_angle(quaternion_error(target, state[:, :4]))
        settle[active & (target_error > tolerance)] = np.nan
        newly_settled = active & (target_error <= tolerance) & np.isnan(settle)
        settle[newly_settled] = (t+step)[newly_settled]
        stage_min = np.minimum.reduce([m[:, 0] for m in (m1, m2, m3, m4)])
        min_sigma[active] = np.minimum(min_sigma[active], stage_min[active])
        stage_max = np.maximum.reduce([m[:, :6] for m in (m1, m2, m3, m4)])
        maxima[active] = np.maximum(maxima[active], stage_max[active])
        saturation_time += step*(m1[:, 3]+2.0*m2[:, 3]+2.0*m3[:, 3]+m4[:, 3])/6.0
        if record_example and active[history_row] and index % HISTORY_STRIDE == 0:
            history["t"].append(float(absolute_t[history_row]))
            history["error_deg"].append(float(np.rad2deg(stage_errors[0][history_row])))
            history["tracking_deg"].append(float(np.rad2deg(m1[history_row, 5])))
            history["sigma"].append(float(m1[history_row, 0]))
            history["momentum"].append(float(m1[history_row, 4]))
            if ray_table is not None:
                history["dev_ray_rad"].append(float(deviation[0, history_row]))
            if extended_diagnostics or record_full:
                history["torque_error"].append(float(m1[history_row, 1]))
            if constrained:
                history["sigma_c"].append(float(m1[history_row, 6]))
        if record_example and time.perf_counter()-progress >= 30.0:
            print(f"B progress: maneuver clock {index*DT:.2f}/{np.max(stops):.2f} s; batch={n}", flush=True)
            progress = time.perf_counter()
    final_ref = np.column_stack((theta, np.zeros((n, 2))))
    absolute_end = offsets+stops if time_offsets is None else offsets+stops+time_offsets
    final_derivative, final_metrics = closed_loop_rhs(state, absolute_end, final_ref,
                                       axes, matrices, inverses, with_disturbance, null,
                                       **steering_options)
    if constrained and box_diagnostics:
        max_member_coordinate = np.maximum(max_member_coordinate,
            np.max(np.abs(member_coordinates(state[:, 7:], gammas)), axis=-1))
    if constrained:
        min_sigma_c = np.minimum(min_sigma_c, final_metrics[:, 6])
        constraint_drift = np.maximum(constraint_drift,
                                      np.abs(state[:, 7:] @ CONSTRAINT_E-constraint_initial))
        first_fold = np.isnan(fold_time) & (final_metrics[:, 6] < SIGMA_FAIL)
        fold_time[first_fold] = absolute_end[first_fold]
    if measure_feedback:
        new_minimum = final_metrics[:, 0] < min_sigma
        min_sigma_time[new_minimum] = stops[new_minimum]
        end_return = np.linalg.norm(cmg.wrap(state[:, 7:]-family(gammas)), axis=-1)
    if ray_table is not None:
        final_deviation, radius, angle = ray_diagnostics(state[:, 7:], ray_table, directions)
        max_ray_deviation = np.maximum(max_ray_deviation, final_deviation)
        for bin_index, (lower, upper) in enumerate(zip(MOMENTUM_BINS[:-1], MOMENTUM_BINS[1:])):
            in_bin = (radius >= lower) & (radius < upper) & np.isfinite(angle)
            hdir_max[:, bin_index] = np.maximum(hdir_max[:, bin_index], np.where(in_bin, angle, -np.inf))
    min_sigma = np.minimum(min_sigma, final_metrics[:, 0])
    maxima = np.maximum(maxima, final_metrics[:, :6])
    final_error = np.rad2deg(quaternion_angle(quaternion_error(target, state[:, :4])))
    rows = []
    for index, pindex in enumerate(plan_index):
        plan = plans[pindex]
        nominal, actual = J0 @ plan.axis, matrices[index] @ plan.axis
        angle = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(nominal, actual)), np.dot(nominal, actual)))
        ratio = np.linalg.norm(actual)/np.linalg.norm(nominal)
        default_travel = reconfiguration_deltas is None and reconfiguration_segments is None
        travel = (plan.reconfiguration_time if default_travel else float(offsets[index]))
        planned_time = (plan.total_time if default_travel
                        else float(offsets[index]+durations[index]))
        row = dict(axis_index=plan.axis_index, e_x=plan.axis[0], e_y=plan.axis[1], e_z=plan.axis[2],
                   theta_deg=np.rad2deg(plan.theta), inertia_case=int(cases[index]),
                   inertia_group="design" if cases[index] in DESIGN_CASES else "Guo_outside",
                   inertia_angle_deg=float(angle), inertia_norm_ratio=float(ratio),
                   stratum=plan.stratum, axis_weight=plan.axis_weight, plan=plan.name,
                   gamma_deg=np.rad2deg(plan.gamma), r_rob=plan.robust_radius,
                   r_cap_raw=plan.raw_cap, r_cap=plan.r_cap, r_peak_plan=plan.reference.peak,
                   eta=ETA, kappa=KAPPA, reconfiguration_time=travel,
                   maneuver_plan_time=plan.reference.duration, plan_time=planned_time,
                   end_time=float(offsets[index]+stops[index]), T_settle=float(settle[index]),
                   settled=bool(np.isfinite(settle[index])),
                   success=bool(min_sigma[index] >= SIGMA_FAIL and np.isfinite(settle[index])),
                   min_sigma=float(min_sigma[index]), max_torque_error=float(maxima[index, 1]),
                   max_gimbal_rate=float(maxima[index, 2]),
                   rate_saturation_fraction=float(saturation_time[index]/stops[index]),
                   peak_momentum=float(maxima[index, 4]),
                   max_tracking_error_deg=float(np.rad2deg(maxima[index, 5])),
                   final_attitude_error_deg=float(final_error[index]),
                   max_reconfiguration_torque=float(reconfig_torque[index]),
                   settle_minus_plan=float(settle[index]-planned_time),
                   settle_over_plan_minus_one=float(settle[index]/planned_time-1.0))
        if reconfiguration_segments is not None:
            row["max_reconfiguration_H"] = float(reconfig_H[index])
        if measure_feedback:
            row.update(end_return_rad=float(end_return[index]),
                       t_min_sigma_frac=float(min_sigma_time[index]/durations[index]),
                       time_sigma_lt_0p2=float(time_below_margin[index]),
                       null_scale_lt1_frac=float(null_limited_time[index]/stops[index]))
        if constrained:
            row.update(min_sigma_c=float(min_sigma_c[index]),
                       constraint_drift_max=float(constraint_drift[index]),
                       time_sigma_c_lt_0p2=float(time_below_constrained_margin[index]),
                       t_fold=float(fold_time[index]) if np.isfinite(fold_time[index]) else None)
        if constrained and box_diagnostics:
            row["max_member_coordinate"] = float(max_member_coordinate[index])
        if ray_table is not None:
            row["max_dev_ray_rad"] = float(max_ray_deviation[index])
            for bin_index, value in enumerate(hdir_max[index]):
                row[f"hdir_dev_deg_bin_{bin_index}"] = float(value) if np.isfinite(value) else np.nan
        rows.append(row)
    if record_example:
        for key, value in zip(history, (absolute_end[history_row], final_error[history_row],
                                       np.rad2deg(final_metrics[history_row, 5]),
                                       final_metrics[history_row, 0], final_metrics[history_row, 4])):
            history[key].append(float(value))
        if ray_table is not None:
            history["dev_ray_rad"].append(float(final_deviation[history_row]))
        if extended_diagnostics or record_full:
            history["torque_error"].append(float(final_metrics[history_row, 1]))
        if constrained:
            history["sigma_c"].append(float(final_metrics[history_row, 6]))
        if record_full:
            append_full_history(state[history_row], final_derivative[history_row])
    return SimulationBatch(rows, state, {key: np.asarray(value) for key, value in history.items()})


def attach_gains(rows):
    """Add paired G_cl columns [1] to simulation rows; return per-pair row lists.

    Q failure is excluded (NaN); P failure with successful Q contributes zero.
    Pair columns are populated only on P's row, preventing duplicate weights.
    """
    lookup = {(r["axis_index"], r["theta_deg"], r["inertia_case"], r["plan"]): r for r in rows}
    pairs = {}
    for p, q in GAIN_PAIRS:
        field = f"G_cl_{p}_vs_{q}"
        pairs[(p, q)] = []
        for row in rows:
            row[field] = np.nan
            if row["plan"] != p:
                continue
            baseline = lookup[(row["axis_index"], row["theta_deg"], row["inertia_case"], q)]
            if baseline["success"]:
                row[field] = 1.0-row["T_settle"]/baseline["T_settle"] if row["success"] else 0.0
            pairs[(p, q)].append(row)
    return pairs


def weighted_quantiles(values, weights, probabilities=(0.25, 0.5, 0.75)):
    """Return inverse empirical-CDF quantiles [input unit] for values and weights [1].

    Nonfinite values are excluded with their original sampling weights. This
    conditions on admissible pairs without rebalancing surviving strata.
    """
    values, weights = np.asarray(values), np.asarray(weights)
    valid = np.isfinite(values) & (weights > 0.0)
    if not np.any(valid):
        return np.full(len(probabilities), np.nan)
    order = np.argsort(values[valid], kind="stable")
    values, weights = values[valid][order], weights[valid][order]
    cumulative = np.cumsum(weights)/np.sum(weights)
    return values[np.minimum(np.searchsorted(cumulative, probabilities, side="left"), len(values)-1)]


def print_summary(reach_map, rows, pairs):
    """Print reach [h0], population-weighted success [1], times [s], gain [1]; return None."""
    zero = int(np.flatnonzero(reach_map.gammas == 0.0)[0])
    for label, radii in (("delta0", reach_map.robust[:, zero]),
                         ("best_gamma_radius", np.max(reach_map.robust, axis=-1))):
        print(f"r_rob {label} [h0]: median={np.median(radii):.6f}, "
              f"fraction_lt_2.4={np.mean(radii < STRATUM_RADIUS):.6f}")
    print("Population strata: " + ", ".join(
        f"{label}={np.count_nonzero(reach_map.strata == label)}/{len(reach_map.axes)}"
        for label in ("b", "o")))
    print(f"MP max momentum residual={reach_map.center.max_momentum_error:.9e} h0")
    if not rows:
        return
    for group in ("design", "Guo_outside"):
        group_rows = [r for r in rows if r["inertia_group"] == group]
        print(f"Group={group}, inertia_cases={sorted({r['inertia_case'] for r in group_rows})}")
        for case in (None, *sorted({r["inertia_case"] for r in group_rows})):
            for stratum in ("all_weighted", "b", "o"):
                selected = [r for r in group_rows if (case is None or r["inertia_case"] == case)
                            and (stratum == "all_weighted" or r["stratum"] == stratum)]
                for plan in PLANS:
                    subset = [r for r in selected if r["plan"] == plan]
                    if not subset:
                        continue
                    success_rate = np.average([r["success"] for r in subset],
                                              weights=[r["axis_weight"] for r in subset])
                    settled = [r for r in subset if r["settled"]]
                    delay = weighted_quantiles([r["settle_minus_plan"] for r in settled],
                                                [r["axis_weight"] for r in settled])[1]
                    increase = weighted_quantiles([r["settle_over_plan_minus_one"] for r in settled],
                                                   [r["axis_weight"] for r in settled])[1]
                    print(f"success group={group} case={case or 'all'} stratum={stratum} plan={plan}: "
                          f"rate={success_rate:.6f}, count={sum(r['success'] for r in subset)}/{len(subset)}, "
                          f"settled={len(settled)}, median_settle_minus_plan={delay:.6f} s, "
                          f"median_settle_over_plan_minus_one={increase:.6f}")
        for theta in sorted({r["theta_deg"] for r in group_rows}):
            for stratum in ("all_weighted", "b", "o"):
                for (p, q), candidates in pairs.items():
                    field = f"G_cl_{p}_vs_{q}"
                    subset = [r for r in candidates if r["inertia_group"] == group
                              and r["theta_deg"] == theta
                              and (stratum == "all_weighted" or r["stratum"] == stratum)]
                    quantiles = weighted_quantiles([r[field] for r in subset],
                                                    [r["axis_weight"] for r in subset])
                    kept = [r for r in subset if np.isfinite(r[field])]
                    print(f"G_cl({p}|{q}) group={group} theta={theta:g} stratum={stratum}: "
                          f"median={quantiles[1]:.9f}, p25={quantiles[0]:.9f}, p75={quantiles[2]:.9f}, "
                          f"pairs={len(kept)}, excluded_Q_fail={len(subset)-len(kept)}, "
                          f"P_fail_zero={sum(not r['success'] for r in kept)}")


def reach_rows(reach_map):
    """Return per-axis CSV rows: axes/directions [1], radii [h0], gamma [deg], strata [label]."""
    zero = int(np.flatnonzero(reach_map.gammas == 0.0)[0])
    travel = np.abs(cmg.wrap(reach_map.gammas))
    rows = []
    for index, axis in enumerate(reach_map.axes):
        best = int(np.lexsort((travel, -reach_map.robust[index]))[0])
        row = dict(axis_index=index, e_x=axis[0], e_y=axis[1], e_z=axis[2],
                   ehat_x=reach_map.directions[index, 0], ehat_y=reach_map.directions[index, 1],
                   ehat_z=reach_map.directions[index, 2], psi_deg=reach_map.psi_deg,
                   sigma_star=reach_map.sigma_star, r_rob_delta0=reach_map.robust[index, zero],
                   r_rob_best_gamma=reach_map.robust[index, best],
                   best_gamma_deg=np.rad2deg(reach_map.gammas[best]),
                   r_reach_center_delta0=reach_map.center.r_reach[index, zero],
                   baseline_r_rob_delta0=reach_map.baseline[index], stratum=reach_map.strata[index])
        rows.append(row)
    return rows


def write_csv(path, rows):
    """Write row dictionaries (units documented by producer) to path [Path]; return None."""
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path.relative_to(ROOT)} ({len(rows)} rows)", flush=True)


def save_figure(path, reach_map, batch, pairs):
    """Save PNG at path from map [h0], simulation rows/history [s,deg,h0], gains [1]; return None."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(3, 2, figsize=(14, 13), constrained_layout=True)
    zero = int(np.flatnonzero(reach_map.gammas == 0.0)[0])
    bins = np.linspace(0.0, R_MAX, HIST_BINS+1)
    for label, values in (("delta=0", reach_map.robust[:, zero]),
                          ("best radius gamma", np.max(reach_map.robust, axis=-1))):
        panels[0, 0].hist(values, bins=bins, alpha=0.55, label=label)
    panels[0, 0].set(xlabel="Robust radius [h0]", ylabel="A population axes")
    panels[0, 0].legend()
    if batch is not None:
        for group, style in (("design", "-"), ("Guo_outside", "--")):
            for index, plan in enumerate(PLANS):
                subset = sorted([r for r in batch.rows if r["inertia_group"] == group
                                 and r["plan"] == plan and r["settled"]], key=lambda r: r["T_settle"])
                if subset:
                    weights = np.array([r["axis_weight"] for r in subset])
                    panels[0, 1].step([r["T_settle"] for r in subset], np.cumsum(weights)/sum(weights),
                                      where="post", color=f"C{index}", linestyle=style,
                                      label=f"{plan} {group} (n={len(subset)})")
            for index, ((p, q), candidates) in enumerate(pairs.items()):
                field = f"G_cl_{p}_vs_{q}"
                subset = sorted([r for r in candidates if r["inertia_group"] == group
                                 and np.isfinite(r[field])], key=lambda r: r[field])
                if subset:
                    weights = np.array([r["axis_weight"] for r in subset])
                    panels[1, 0].step([r[field] for r in subset], np.cumsum(weights)/sum(weights),
                                      where="post", color=f"C{index}", linestyle=style,
                                      label=f"{p}|{q} {group}")
        panels[0, 1].set(xlabel="T_settle incl. reconfiguration [s]", ylabel="Weighted CDF (settled)")
        panels[1, 0].set(xlabel="G_cl (P failure = 0, Q failure excluded)", ylabel="Weighted CDF")
        panels[0, 1].legend(fontsize=7)
        panels[1, 0].legend(fontsize=7)
        history = batch.history
        panels[1, 1].plot(history["t"], history["error_deg"], label="target error")
        panels[1, 1].plot(history["t"], history["tracking_deg"], label="tracking error")
        panels[1, 1].axhline(SETTLING_ERROR_DEG, linestyle=":", color="gray")
        panels[1, 1].set(yscale="symlog", ylabel="Attitude error [deg]")
        panels[1, 1].legend()
        panels[2, 0].plot(history["t"], history["sigma"])
        panels[2, 0].axhline(SIGMA_FAIL, linestyle=":", color="red", label="failure threshold")
        panels[2, 0].set(ylabel="sigma_min [h0/rad]")
        panels[2, 0].legend()
        panels[2, 1].plot(history["t"], history["momentum"])
        panels[2, 1].set(ylabel="||H|| [h0]")
        first = batch.rows[0]
        for panel in (panels[1, 1], panels[2, 0], panels[2, 1]):
            panel.set(xlabel="Absolute time [s]", title=f"Example axis {first['axis_index']}, "
                      f"{first['theta_deg']:g} deg, {first['plan']}, case {first['inertia_case']}")
    else:
        for panel in list(panels.flat)[1:]:
            panel.text(0.5, 0.5, "Part A only: no closed-loop simulation", ha="center", va="center")
    for panel in panels.flat:
        panel.grid(alpha=0.25)
    fig.suptitle(f"T005: psi={reach_map.psi_deg:g} deg, sigma*={reach_map.sigma_star:.2f}; "
                 f"{len(reach_map.axes)} A axes; kappa={KAPPA:.6f}, eta={ETA:g}\n"
                 "19-ray MP approximation; fixed SR; instantaneous gimbal rates")
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    print(f"Wrote {path.relative_to(ROOT)}", flush=True)


def main():
    """Parse CLI units [deg,h0/rad], execute requested parts, print/write results; return None."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("A", "B", "all"), default="all")
    parser.add_argument("--psi-deg", type=float, default=PSI_DEG)
    parser.add_argument("--sigma-star", type=float, default=SIGMA_STAR)
    parser.add_argument("--quick", action="store_true", help="30 A axes, gamma 30 deg, up to 8 B axes, cases 1/2, theta 90 deg")
    args = parser.parse_args()
    if not 0.0 <= args.psi_deg < 90.0 or args.sigma_star <= 0.0:
        parser.error("Require 0 <= psi-deg < 90 and sigma-star > 0.")
    count = QUICK_N_AXES if args.quick else N_AXES
    gamma_step = QUICK_GAMMA_STEP_DEG if args.quick else GAMMA_STEP_DEG
    per_stratum = QUICK_TARGETS_PER_STRATUM if args.quick else TARGETS_PER_STRATUM
    angles = QUICK_THETA_DEG if args.quick else THETA_DEG
    case_ids, inertias = inertia_cases(args.quick)
    gammas = np.deg2rad(np.arange(-180.0, 180.0, gamma_step))
    axes = fibonacci_sphere(count)
    suffix = f"psi{args.psi_deg:g}_s{args.sigma_star:.2f}" + ("_quick" if args.quick else "")
    data_path = ROOT / "results/data" / f"{OUTPUT_DATE}_robust_reach_{suffix}.csv"
    closed_path = ROOT / "results/data" / f"{OUTPUT_DATE}_closed_loop_{suffix}.csv"
    figure_path = ROOT / "results/figures" / f"{OUTPUT_DATE}_closed_loop_{suffix}.png"
    print(f"Parameters: part={args.part}, mode={'quick' if args.quick else 'default'}, "
          f"A axes={count}, gamma step={gamma_step:g} deg, B axes<=2*{per_stratum}, theta={angles}")
    print(f"psi={args.psi_deg:g} deg, sigma_star={args.sigma_star:g} h0/rad, rays=19, "
          f"DR={DR} h0, R_MAX={R_MAX} h0, beta={cmg.BETA_DEG} deg")
    print(f"h0={H0} N m s, gimbal rate max={GIMBAL_RATE_MAX} rad/s, torque max={TAU_MAX} N m, "
          f"R0={R0}, kappa={KAPPA:.12f}, eta={ETA}")
    print(f"DT={DT} s, tail={SETTLING_TAIL} s, settle={SETTLING_ERROR_DEG} deg, "
          f"sigma_fail={SIGMA_FAIL}, wn={WN}, xi={XI}, lambda0={LAMBDA0}, mu={MU}, seed={RANDOM_SEED}")
    print(f"J0 [kg m2]=\n{J0}\ninertia cases={case_ids.tolist()}, disturbance=Guo Table 2")
    print("Assumptions: zero initial total momentum; no gimbal acceleration limit; "
          "MP cone is a closed-loop approximation with 19 discrete rays; fixed SR parameters.\n"
          "Strata use default psi10/s0.20 reach; quantiles are weighted inverse empirical CDF. "
          "Part B recomputes its required A profiles.\n"
          "Guo case 2 is reported separately from design cases 1,3,4,5; "
          "reconfiguration is excluded from sigma failure checks, included in total time.", flush=True)
    started = time.perf_counter()
    reach_map = compute_reach_map(axes, gammas, args.psi_deg, args.sigma_star)
    print(f"A completed in {time.perf_counter()-started:.3f} s", flush=True)
    write_csv(data_path, reach_rows(reach_map))
    batch, pairs, rows = None, {}, []
    if args.part in ("B", "all"):
        selected, weights = select_targets(reach_map, per_stratum)
        plans = make_plans(reach_map, selected, weights, angles)
        print(f"B selected axis indices={selected.tolist()}, simulations={len(plans)*len(case_ids)}", flush=True)
        batch = simulate_batch(plans, case_ids, inertias, record_example=True)
        rows = batch.rows
        for row in rows:
            row.update(psi_deg=args.psi_deg, sigma_star=args.sigma_star,
                       within_direction_radius_envelope=bool(row["inertia_angle_deg"] <= args.psi_deg
                                                              and row["inertia_norm_ratio"] <= 1.0/KAPPA))
        pairs = attach_gains(rows)
        write_csv(closed_path, rows)
    print_summary(reach_map, rows, pairs)
    save_figure(figure_path, reach_map, batch, pairs)
    print(f"Elapsed: {time.perf_counter()-started:.3f} s", flush=True)


if __name__ == "__main__":
    main()
