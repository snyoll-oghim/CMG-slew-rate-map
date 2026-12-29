"""Rate-limited eigenaxis rest-to-rest times for the Wie four-CMG pyramid.

Assumptions: zero total angular momentum, no disturbances, body coordinates,
and h = -J omega. The maneuver follows only the Moore-Penrose radial path,
with exact commanded torque and no null motion or body-rotation coupling.
Gimbals track commanded rates instantly; acceleration limits are omitted.
The prescribed H = 0 family is used only for the initial reconfiguration.
Results are grid minima within these paths, a sufficient construction rather
than a global minimum over all possible gimbal trajectories.

Momentum radii are in units of one rotor's h0; physical time is in seconds.
Run from the repository root with .venv/bin/python code/rate_limited_time.py
(add --quick for 50 axes and a 15-degree reconfiguration grid).
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

import cmg_pyramid as cmg

J = np.array([[1800.0, -50.0, -15.0],
              [-50.0, 2050.0, 32.0],
              [-15.0, 32.0, 1840.0]])  # kg m**2
H0 = 50.0  # N m s per rotor
GIMBAL_RATE_MAX = 1.0  # rad/s
TAU_MAX = H0 * GIMBAL_RATE_MAX  # N m
R0 = 1.154640941934  # h0; fixed conservative radius
SIGMA_STOP = 0.05  # h0/rad
DR = 2e-3  # h0
R_MAX = 3.3  # h0
N_TARGET_AXES = 200
QUICK_N_TARGET_AXES = 50
THETA_DEG = (60.0, 90.0, 120.0, 180.0)
GAMMA_STEP_DEG = 5.0
QUICK_GAMMA_STEP_DEG = 15.0
TIME_TOL = 1e-9  # s; fixed V5 tolerance
OUTPUT_DATE = "20261125"
ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "results/data" / f"{OUTPUT_DATE}_rate_limited_time.csv"
FIGURE_PATH = ROOT / "results/figures" / f"{OUTPUT_DATE}_rate_limited_time.png"
FIGURE_DPI = 160
HIST_BINS = 20
EXAMPLE_AXIS_INDEX = 0
EXAMPLE_THETA_DEG = 90.0
CSV_FIELDS = (
    "e_x", "e_y", "e_z", "theta_deg", "ehat_x", "ehat_y", "ehat_z",
    "r_reach_delta0", "T_B0", "rp_B0", "T_D0", "rp_D0", "T_R", "rp_R",
    "gamma_R_deg", "reconfig_time_R", "G_R", "G_D0",
)


@dataclass
class PathProfiles:
    """Radial grid [h0], rates (..., nr) [h0/s], reach (...) [h0], error [h0].

    Zero rates mark unavailable points, including singular initial states.
    max_momentum_error is the largest RK4 residual ||H-H_initial-r*ehat||.
    """

    radii: np.ndarray
    rdot_max: np.ndarray
    r_reach: np.ndarray
    max_momentum_error: float


def family(gamma):
    """Map gamma (...) [rad] to the H = 0 configuration (..., 4) [rad]."""
    gamma = np.asarray(gamma, dtype=float)
    return np.stack((gamma, -gamma, gamma, -gamma), axis=-1)


def fibonacci_sphere(count):
    """Return count [integer] Fibonacci unit axes (count, 3) [dimensionless]."""
    index = np.arange(count, dtype=float)
    z = 1.0 - 2.0 * (index + 0.5) / count
    azimuth = np.pi * (3.0 - np.sqrt(5.0)) * index
    radius = np.sqrt(1.0 - z * z)
    return np.column_stack((radius * np.cos(azimuth),
                            radius * np.sin(azimuth), z))


def momentum_directions(axes):
    """Map unit axes (..., 3) [1] to ehat (..., 3) [1], ||Je|| (...) [kg m**2]."""
    je = np.asarray(axes, dtype=float) @ J.T
    inertia = np.linalg.norm(je, axis=-1)
    # Positive eigenaxis rotation requires CMG momentum in the -Je direction.
    return -je / inertia[..., None], inertia


def mp_derivative(delta, directions):
    """Return MP derivatives (n, 4) [rad/h0] and regular flags (n,) [bool].

    Inputs are delta (n, 4) [rad] and unit directions (n, 3) [1]. States
    below SIGMA_STOP [h0/rad] return zero derivatives and false flags;
    no damped inverse, torque-error allowance, or null term is introduced.
    """
    a = cmg.jacobian(delta)
    transpose = a.swapaxes(-1, -2)
    gram = a @ transpose
    regular = np.linalg.eigvalsh(gram)[:, 0] >= SIGMA_STOP**2
    derivative = np.zeros_like(delta, dtype=float)
    if np.any(regular):
        dual = np.linalg.solve(gram[regular], directions[regular, :, None])
        derivative[regular] = (transpose[regular] @ dual)[..., 0]
    return derivative, regular


def radial_rate(derivative):
    """Map nonzero MP derivatives (..., 4) [rad/h0] to maximum rates (...) [h0/s]."""
    return np.minimum(TAU_MAX / H0,
                      GIMBAL_RATE_MAX / np.max(np.abs(derivative), axis=-1))


def trace_paths(delta0, directions):
    """Integrate batched MP paths from delta0 (..., 4) [rad], directions (..., 3) [1].

    Leading dimensions broadcast. Return PathProfiles with DR-spaced radii
    [h0] up to R_MAX, feasible rates [h0/s], and last accepted radii [h0].
    Conservatively reject a whole step if any RK4 stage or its endpoint has
    sigma_min < SIGMA_STOP; never resume a path beyond a rejected step.
    """
    delta0 = np.asarray(delta0, dtype=float)
    directions = np.asarray(directions, dtype=float)
    shape = np.broadcast_shapes(delta0.shape[:-1], directions.shape[:-1])
    delta = np.broadcast_to(delta0, shape + (4,)).reshape(-1, 4).copy()
    directions = np.broadcast_to(directions, shape + (3,)).reshape(-1, 3)
    initial_h = cmg.H(delta)
    radii = np.linspace(0.0, R_MAX, int(round(R_MAX / DR)) + 1)
    rates = np.zeros((len(delta), len(radii)))
    reach = np.zeros(len(delta))
    derivative, active = mp_derivative(delta, directions)
    rates[active, 0] = radial_rate(derivative[active])
    max_error = 0.0

    for step_index in range(1, len(radii)):
        indices = np.flatnonzero(active)
        if len(indices) == 0:
            break
        step = radii[step_index] - radii[step_index - 1]
        x, ehat, k1 = delta[indices], directions[indices], derivative[indices]
        k2, ok2 = mp_derivative(x + step * k1 / 2.0, ehat)
        k3, ok3 = mp_derivative(x + step * k2 / 2.0, ehat)
        k4, ok4 = mp_derivative(x + step * k3, ehat)
        next_delta = x + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        next_derivative, ok_end = mp_derivative(next_delta, ehat)
        accepted = ok2 & ok3 & ok4 & ok_end
        active[indices[~accepted]] = False
        kept = indices[accepted]
        delta[kept] = next_delta[accepted]
        derivative[kept] = next_derivative[accepted]
        rates[kept, step_index] = radial_rate(next_derivative[accepted])
        reach[kept] = radii[step_index]
        if len(kept):
            residual = cmg.H(delta[kept]) - initial_h[kept] - radii[step_index] * directions[kept]
            max_error = max(max_error, float(np.max(np.linalg.norm(residual, axis=-1))))

    return PathProfiles(radii, rates.reshape(shape + (len(radii),)),
                        reach.reshape(shape), max_error)


def acceleration_integrals(radii, rdot_max, inertia):
    """Return trapezoidal t_acc (..., nr) [s] and theta_acc (..., nr) [rad].

    Inputs: increasing radii (nr,) [h0] starting at zero, rdot_max (..., nr)
    [h0/s], and broadcastable inertia (...) = ||Je|| [kg m**2]. A zero rate
    means unavailable; integrals are infinite after the last feasible point.
    """
    radii, rdot_max = np.asarray(radii), np.asarray(rdot_max, dtype=float)
    inverse_rate = np.full_like(rdot_max, np.inf)
    np.divide(1.0, rdot_max, out=inverse_rate, where=rdot_max > 0.0)
    zero = np.zeros_like(inverse_rate[..., :1])
    half_steps = np.diff(radii) / 2.0
    t_acc = np.concatenate((zero, np.cumsum(
        half_steps * (inverse_rate[..., :-1] + inverse_rate[..., 1:]), axis=-1)), axis=-1)
    # The r=0 integrand is zero even for an unavailable initial configuration.
    weighted = np.concatenate((zero, radii[1:] * inverse_rate[..., 1:]), axis=-1)
    theta_acc = np.concatenate((zero, np.cumsum(
        half_steps * (weighted[..., :-1] + weighted[..., 1:]), axis=-1)), axis=-1)
    return t_acc, theta_acc * (H0 / np.asarray(inertia))[..., None]


def minimum_time(radii, rdot_max, inertia, theta, r_cap=np.inf):
    """Return grid-minimum rest-to-rest time (...) [s] and peak radius (...) [h0].

    Inputs: radii (nr,) [h0], rates (..., nr) [h0/s], inertia (...) [kg m**2],
    angle theta (...) [rad], and cap r_cap (...) [h0]. Leading dimensions
    broadcast. Scan only positive grid peaks with 2*theta_acc <= theta and
    r_p <= r_cap. Return (infinity, 0) if there is no feasible positive peak.
    """
    radii = np.asarray(radii)
    t_acc, theta_acc = acceleration_integrals(radii, rdot_max, inertia)
    remaining = np.asarray(theta)[..., None] - 2.0 * theta_acc[..., 1:]
    speed = radii[1:] * (H0 / np.asarray(inertia))[..., None]
    # Admit an equality rounded upward by one ULP, with zero coast time.
    angle_limit = np.nextafter(np.asarray(theta)[..., None], np.inf)
    feasible = ((radii[1:] <= np.asarray(r_cap)[..., None])
                & (np.asarray(rdot_max)[..., 1:] > 0.0)
                & (2.0 * theta_acc[..., 1:] <= angle_limit))
    times = np.where(feasible, 2.0 * t_acc[..., 1:]
                     + np.maximum(remaining, 0.0) / speed, np.inf)
    best = np.argmin(times, axis=-1)
    best_time = np.take_along_axis(times, best[..., None], axis=-1)[..., 0]
    return best_time, np.where(np.isfinite(best_time), radii[best + 1], 0.0)


def compute_targets(axes, gammas):
    """Return (CSV rows, PathProfiles) for unit axes (n, 3) [1], gammas (ng,) [rad].

    Gammas must include zero. Rows cover THETA_DEG [deg], with times [s],
    radii [h0], gamma [deg], and dimensionless directions and gains.
    All direction/configuration paths are integrated together; each axis's
    small timing batch covers every gamma and angle without a large 4-D array.
    """
    axes, gammas = np.asarray(axes), np.asarray(gammas)
    zero_index = int(np.flatnonzero(gammas == 0.0)[0])
    directions, inertia = momentum_directions(axes)
    profiles = trace_paths(family(gammas)[None, :, :], directions[:, None, :])
    travel = np.abs((gammas + np.pi) % (2.0 * np.pi) - np.pi) / GIMBAL_RATE_MAX
    theta = np.deg2rad(THETA_DEG)
    rows = []
    for index, axis in enumerate(axes):
        rates = profiles.rdot_max[index]
        family_times, family_peaks = minimum_time(
            profiles.radii, rates, inertia[index], theta[:, None], profiles.r_reach[index])
        b0_times, b0_peaks = minimum_time(
            profiles.radii, rates[zero_index], inertia[index], theta, R0)
        total = family_times + travel[None, :]
        best = np.argmin(total, axis=-1)
        for angle_index, theta_deg in enumerate(THETA_DEG):
            gamma_index = best[angle_index]
            t_b0 = b0_times[angle_index]
            t_d0 = family_times[angle_index, zero_index]
            t_r = total[angle_index, gamma_index]
            values = (
                *axis, theta_deg, *directions[index], profiles.r_reach[index, zero_index],
                t_b0, b0_peaks[angle_index], t_d0, family_peaks[angle_index, zero_index],
                t_r, family_peaks[angle_index, gamma_index], np.rad2deg(gammas[gamma_index]),
                travel[gamma_index], 1.0 - t_r / t_b0, 1.0 - t_d0 / t_b0,
            )
            if not np.all(np.isfinite(values)):
                raise RuntimeError("A target has no finite feasible maneuver.")
            rows.append(dict(zip(CSV_FIELDS, map(float, values))))
    return rows, profiles


def ordering_violations(rows):
    """Return V5 violation counts (D0 > B0, R > D0) from target rows with times [s]."""
    return (sum(row["T_D0"] > row["T_B0"] + TIME_TOL for row in rows),
            sum(row["T_R"] > row["T_D0"] + TIME_TOL for row in rows))


def print_summary(rows, profiles, gammas):
    """Print gain [1], delta0 reach [h0], selected gamma [deg], RK4 error [h0]; return None."""
    for theta_deg in THETA_DEG:
        selected = [row for row in rows if row["theta_deg"] == theta_deg]
        for gain in ("G_R", "G_D0"):
            q25, median, q75, maximum = np.percentile([row[gain] for row in selected], [25, 50, 75, 100])
            print(f"theta={theta_deg:g} deg {gain}: median={median:.9f}, "
                  f"p25={q25:.9f}, p75={q75:.9f}, max={maximum:.9f}")
    zero_index = int(np.flatnonzero(gammas == 0.0)[0])
    minimum, q25, median, q75, maximum = np.percentile(profiles.r_reach[:, zero_index], [0, 25, 50, 75, 100])
    print(f"r_reach_delta0 [h0] (one value per axis): min={minimum:.6f}, "
          f"p25={q25:.6f}, median={median:.6f}, p75={q75:.6f}, max={maximum:.6f}")
    chosen, counts = np.unique([row["gamma_R_deg"] for row in rows], return_counts=True)
    print("Selected gamma_R [deg]: " + ", ".join(
        f"{gamma:g}:{count}" for gamma, count in zip(chosen, counts)))
    print(f"Max RK4 momentum residual ||H-H_initial-r*ehat|| = {profiles.max_momentum_error:.9e} h0")


def save_figure(rows, profiles, axes, gammas):
    """Write FIGURE_PATH from rows [s, h0, deg], profiles [h0, s], axes [1], gammas [rad].

    Return None. Plot both gain distributions by angle and one axis's rate
    [h0/s] and acceleration-time [s] curves for delta0 and its 90-degree R choice.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(3, 2, figsize=(12, 11), constrained_layout=True)
    gain_max = max(row["G_R"] for row in rows)
    bins = np.linspace(0.0, max(gain_max, np.finfo(float).eps), HIST_BINS + 1)
    for panel, theta_deg in zip(panels.flat, THETA_DEG):
        selected = [row for row in rows if row["theta_deg"] == theta_deg]
        for gain, color in (("G_D0", "tab:orange"), ("G_R", "tab:blue")):
            panel.hist([row[gain] for row in selected], bins=bins, alpha=0.6, label=gain, color=color)
        panel.set(title=f"Rotation angle {theta_deg:g} deg", xlabel="G = 1 - T / T_B0", ylabel="Target count")
        panel.legend()

    example = rows[EXAMPLE_AXIS_INDEX * len(THETA_DEG) + THETA_DEG.index(EXAMPLE_THETA_DEG)]
    zero_index = int(np.flatnonzero(gammas == 0.0)[0])
    best_index = int(np.argmin(np.abs(np.rad2deg(gammas) - example["gamma_R_deg"])))
    _, inertia = momentum_directions(axes[EXAMPLE_AXIS_INDEX])
    for gamma_index, label in ((zero_index, "delta0"),
                               (best_index, f"R: gamma={example['gamma_R_deg']:g} deg")):
        rates = profiles.rdot_max[EXAMPLE_AXIS_INDEX, gamma_index]
        t_acc, _ = acceleration_integrals(profiles.radii, rates, inertia)
        valid = rates > 0.0
        panels[2, 0].plot(profiles.radii[valid], rates[valid], label=label)
        panels[2, 1].plot(profiles.radii[valid], t_acc[valid], label=label)
    panels[2, 0].set(ylabel="Maximum radial rate [h0/s]")
    panels[2, 1].set(ylabel="Acceleration time [s]")
    for panel in panels[2]:
        panel.axvline(R0, color="gray", linestyle="--", label="B0 radius cap")
        panel.set(xlabel="Momentum radius r [h0]")
        panel.legend()
        panel.grid(alpha=0.25)
    axis = axes[EXAMPLE_AXIS_INDEX]
    fig.suptitle(f"Rate-limited eigenaxis maneuvers: {len(axes)} axes, "
                 f"gamma step {np.rad2deg(gammas[1] - gammas[0]):g} deg\n"
                 f"Example e=({axis[0]:.3f}, {axis[1]:.3f}, {axis[2]:.3f}), "
                 f"R choice at {EXAMPLE_THETA_DEG:g} deg; t_acc excludes reconfiguration")
    fig.savefig(FIGURE_PATH, dpi=FIGURE_DPI)
    plt.close(fig)


def main():
    """Read --quick [flag], compute fixed targets, print checks, write CSV/PNG; return None."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="50 axes, 15-degree gamma grid")
    args = parser.parse_args()
    count = QUICK_N_TARGET_AXES if args.quick else N_TARGET_AXES
    gamma_step = QUICK_GAMMA_STEP_DEG if args.quick else GAMMA_STEP_DEG
    gammas = np.deg2rad(np.arange(-180.0, 180.0, gamma_step))
    axes = fibonacci_sphere(count)
    print(f"Parameters: mode={'quick' if args.quick else 'default'}, axes={count}, "
          f"theta_deg={THETA_DEG}, targets={count * len(THETA_DEG)}")
    print(f"beta={cmg.BETA_DEG} deg, h0={H0} N m s, gimbal_rate_max={GIMBAL_RATE_MAX} rad/s, "
          f"tau_max={TAU_MAX} N m\nJ [kg m**2]=\n{J}")
    print(f"DR={DR} h0, R_MAX={R_MAX} h0, SIGMA_STOP={SIGMA_STOP} h0/rad, r0={R0} h0")
    print(f"gamma=[-180, 180) deg, step={gamma_step:g} deg, configurations={len(gammas)}, "
          f"V5 tolerance={TIME_TOL} s")
    print("Assumptions: h=-J*omega; MP only; no disturbances, body-rotation coupling, "
          "or gimbal acceleration limit; instantaneous rate tracking.\n"
          "RK4 stop: last grid point before any stage/endpoint falls below SIGMA_STOP; "
          "singular starts unavailable. Peaks use the radial grid only.", flush=True)
    started = time.perf_counter()
    rows, profiles = compute_targets(axes, gammas)
    violations = ordering_violations(rows)
    print(f"V5: D0 <= B0 + 1e-9 violations={violations[0]}; "
          f"R <= D0 + 1e-9 violations={violations[1]}; total violations={sum(violations)}")
    if sum(violations):
        raise RuntimeError("V5 ordering failed.")
    print_summary(rows, profiles, gammas)
    with CSV_PATH.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    save_figure(rows, profiles, axes, gammas)
    print(f"Wrote {CSV_PATH.relative_to(ROOT)} ({len(rows)} rows)")
    print(f"Wrote {FIGURE_PATH.relative_to(ROOT)}")
    print(f"Elapsed: {time.perf_counter() - started:.3f} s", flush=True)


if __name__ == "__main__":
    main()
