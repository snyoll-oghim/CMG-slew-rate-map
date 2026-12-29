"""T006: paired null-feedback arms on the unchanged T005 Guo-candidate Rg plans.

Run --quick for eight of the original 48 sampled axes, inertia cases 1/2,
90 deg and main gains only. The default experiment uses all 48 axes, two
angles, six inertias and the prescribed seven arm/gain combinations.
Assumptions: a two-sided center MP path is a reference, not a cone cross-section;
fixed gains, instantaneous gimbal-rate tracking, no acceleration limit,
and the original open-loop reconfiguration with the controller disabled.
All physical/control/planning constants are imported unchanged from T005.
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

import robust_closed_loop as rcl

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DATE = "20261126"
BASELINE_PATH = ROOT / "results/data/20261125_t005_guo_candidates.csv"
GUO_GAMMAS_DEG = (-180.0, -120.0, -60.0, 0.0, 60.0, 120.0)
MAIN_GAIN = 1.0
SENSITIVITY_GAINS = (0.3, 3.0)
QUICK_PER_STRATUM = 4
QUICK_THETA_DEG = (90.0,)
QUICK_CASE_IDS = (1, 2)
WORST_INERTIA_CASE = 6
WORST_INERTIA_FRACTION = 0.1
SIGMA_LEVELS = (0.02, 0.1, 0.2)  # normalized h0/rad
FULL_DESIGN_ROWS = 384
ARM_NAMES = {0: "none", 1: "ray", 2: "gradient"}
FIGURE_DPI = 160
HIST_BINS = 16


def baseline_rows():
    """Read fixed T005 CSV; return Rg rows (strings, original CSV units)."""
    with BASELINE_PATH.open(newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["plan"] == "Rg"]


def row_key(row):
    """Map a simulation/CSV row to (axis ID [int], theta [deg], inertia ID [int])."""
    return int(row["axis_index"]), float(row["theta_deg"]), int(row["inertia_case"])


def experiment_inertias(quick=False):
    """Return IDs [int], J stack [kg m2], and worst-case Delta J [kg m2].

    Case 6 has Frobenius perturbation fraction exactly 0.1 up to roundoff;
    its rank-one direction is the minimum-eigenvalue unit vector of J0.
    quick=True returns cases 1/2 but still reports the case-6 construction.
    """
    ids, matrices = rcl.inertia_cases()
    _, eigenvectors = np.linalg.eigh(rcl.J0)
    u = eigenvectors[:, 0]
    perturbation = WORST_INERTIA_FRACTION*np.linalg.norm(rcl.J0, "fro")*np.outer(u, u)
    ids = np.append(ids, WORST_INERTIA_CASE)
    matrices = np.concatenate((matrices, (rcl.J0+perturbation)[None]), axis=0)
    if quick:
        keep = np.isin(ids, QUICK_CASE_IDS)
        ids, matrices = ids[keep], matrices[keep]
    return ids, matrices, perturbation


def select_experiment(quick=False):
    """Return Rg plans, IDs [int], J [kg m2], and example key [ID,deg,ID].

    The 200-axis gamma=0 strata and seeded select_targets call reproduce the
    previous 48-axis sample. Assumption: quick uses the first four sampled
    axes of each stratum, with weights renormalized to the same population.
    Quick computes other Guo paths only for those eight axes; unselected
    gamma paths cannot affect stratification or the independent Rg plans.
    Plans/cases are reordered only to record a prior violating row first.
    """
    axes = rcl.fibonacci_sphere(rcl.N_AXES)
    map_gammas = np.array([0.0]) if quick else np.deg2rad(GUO_GAMMAS_DEG)
    print("Building 200-axis strata; quick limits other Guo paths to its selected axes."
          if quick else "Building the full 200-axis Guo map.", flush=True)
    reach_map = rcl.compute_reach_map(axes, map_gammas)
    selected, weights = rcl.select_targets(reach_map)
    previous = baseline_rows()
    old_indices = list(dict.fromkeys(int(row["axis_index"]) for row in previous))
    matches = selected.tolist() == old_indices
    print(f"selected axes (48, seed={rcl.RANDOM_SEED}): {selected.tolist()}")
    print(f"Previous T005 Rg axis IDs/order match: {matches}", flush=True)
    if not matches:
        raise RuntimeError("The fixed T005 axis sample did not reproduce.")
    if quick:
        selected = np.concatenate([selected[reach_map.strata[selected] == label][:QUICK_PER_STRATUM]
                                   for label in ("b", "o")])
        weights = np.array([np.mean(reach_map.strata == reach_map.strata[index])
                            / np.sum(reach_map.strata[selected] == reach_map.strata[index])
                            for index in selected])
    angles = QUICK_THETA_DEG if quick else rcl.THETA_DEG
    planning_map = (rcl.compute_reach_map(axes[selected], np.deg2rad(GUO_GAMMAS_DEG))
                    if quick else reach_map)
    planning_indices = np.arange(len(selected)) if quick else selected
    plans = [replace(plan, name="Rg", axis_index=int(selected[plan.axis_index]) if quick else plan.axis_index)
             for plan in rcl.make_plans(planning_map, planning_indices, weights, angles) if plan.name == "R"]
    ids, inertias, perturbation = experiment_inertias(quick)
    candidates = [row for row in previous if int(row["axis_index"]) in selected
                  and float(row["theta_deg"]) in angles and int(row["inertia_case"]) in ids
                  and float(row["min_sigma"]) < rcl.SIGMA_STAR]
    candidates.sort(key=lambda row: int(row["inertia_case"]) not in rcl.DESIGN_CASES)
    example_key = row_key(candidates[0])
    example_index = next(index for index, plan in enumerate(plans)
                         if (plan.axis_index, float(np.rad2deg(plan.theta))) == example_key[:2])
    plans.insert(0, plans.pop(example_index))
    order = np.r_[np.flatnonzero(ids == example_key[2]), np.flatnonzero(ids != example_key[2])]
    ids, inertias = ids[order], inertias[order]
    eigenvalue_min = np.linalg.eigvalsh(rcl.J0)[0]
    print(f"Run axes ({len(selected)}): {selected.tolist()}; case order: {ids.tolist()}")
    print(f"Example (axis,theta_deg,case)={example_key}; prior sigma* violation")
    map_error = max(reach_map.center.max_momentum_error, planning_map.center.max_momentum_error)
    print(f"Map maximum MP momentum residual={map_error:.9e} h0")
    print(f"Case 6: ||Delta J||_F/||J0||_F={np.linalg.norm(perturbation)/np.linalg.norm(rcl.J0):.12f}; "
          f"max ||Je||/||J0e||={1.0+np.linalg.norm(perturbation)/eigenvalue_min:.12f}", flush=True)
    return plans, ids, inertias, example_key


def center_ray_table(plans, case_count):
    """Return RayTable (Plan x case order) [rad,h0] for plans and case_count [int].

    Trace both +ehat and -ehat from family(gamma*) with the same DR, R_MAX
    and sigma*=0.2 RK-stage/endpoint stop rule. Reverse the negative branch
    onto signed coordinates, include r=0 once, and retain NaN end padding.
    """
    directions, _ = rcl.momentum_directions(np.array([plan.axis for plan in plans]))
    initial = rcl.family(np.array([plan.gamma for plan in plans]))
    positive = rcl.trace_paths(initial, directions, store_rates=False, store_deltas=True)
    negative = rcl.trace_paths(initial, -directions,
                               store_rates=False, store_deltas=True)
    radii = np.concatenate((-negative.radii[:0:-1], positive.radii))
    deltas = np.concatenate((negative.deltas[:, :0:-1], positive.deltas), axis=1)
    return rcl.RayTable(np.repeat(deltas, case_count, axis=0), radii,
                        np.repeat(directions, case_count, axis=0))


def arm_settings(quick=False):
    """Return (arm ID, gain) pairs; ray gain [1/s], gradient gain [rad/s per D-gradient]."""
    gains = (MAIN_GAIN,) if quick else (MAIN_GAIN, *SENSITIVITY_GAINS)
    return [(0, 0.0)] + [(arm, gain) for arm in (1, 2) for gain in gains]


def print_parameters(quick):
    """Print experiment flags [bool] and fixed parameters with units; return None."""
    print(f"T006 null feedback; mode={'quick' if quick else 'full'}; output date={OUTPUT_DATE}")
    print(f"Map axes={rcl.N_AXES}; Guo gamma candidates={GUO_GAMMAS_DEG} deg; "
          f"psi={rcl.PSI_DEG} deg; sigma*={rcl.SIGMA_STAR} h0/rad; seed={rcl.RANDOM_SEED}")
    print(f"Sample axes={2*QUICK_PER_STRATUM if quick else 2*rcl.TARGETS_PER_STRATUM}; "
          f"theta={QUICK_THETA_DEG if quick else rcl.THETA_DEG} deg; "
          f"cases={QUICK_CASE_IDS if quick else (1, 2, 3, 4, 5, 6)}")
    print(f"Arms/gains={arm_settings(quick)}; k_r [1/s]; k_g [rad/s per unit D-gradient]")
    print(f"kappa={rcl.KAPPA}; eta={rcl.ETA}; WN={rcl.WN} rad/s; XI={rcl.XI}; "
          f"SR lambda0={rcl.LAMBDA0}; mu={rcl.MU}; DT={rcl.DT} s; tail={rcl.SETTLING_TAIL} s")
    print(f"DR={rcl.DR} h0; R_MAX={rcl.R_MAX} h0; h0={rcl.H0} N m s; "
          f"gimbal limit={rcl.GIMBAL_RATE_MAX} rad/s; SIGMA_FAIL={rcl.SIGMA_FAIL} h0/rad")
    print(f"J0 [kg m2]=\n{rcl.J0}")
    print("Center coordinate: r=ehat.H [h0], ehat=-J0 e/||J0 e||; "
          "two-sided MP paths, each traced up to R_MAX with the same sigma* stop rule.")
    print("Assumptions: one two-sided center path (not a cone cross-section); fixed null gains; no gimbal "
          "acceleration limit; reconfiguration remains open loop. Torque rates have priority.")
    print("Diagnostics: RK4-weighted time indicators; null clipping fraction divides by maneuver+tail; "
          "H direction is undefined at numerical zero; unvisited bins are NaN. "
          "Rate saturation includes torque limiting and null clipping. "
          "Only success rates are stratum-weighted; time/deviation summaries are unweighted.", flush=True)


def finite_summary(values):
    """Return finite median, maximum [input units] and count [int] for numeric values."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan, 0
    return float(np.median(values)), float(np.max(values)), len(values)


def print_summary(rows, quick):
    """Print arm/gain metrics [s,rad,normalized sigma,unit fractions] from simulation rows."""
    baseline = {row_key(row): row for row in rows if row["arm"] == 0}
    for group, case_ids in (("design", rcl.DESIGN_CASES), ("case 2 (Guo)", (2,)),
                            ("case 6 (worst 10%)", (WORST_INERTIA_CASE,))):
        subset = [row for row in rows if row["inertia_case"] in case_ids]
        if not subset:
            print(f"{group}: not run in --quick")
            continue
        for arm, gain in arm_settings(quick):
            selected = [row for row in subset if (row["arm"], row["gain"]) == (arm, gain)]
            sigma = np.array([row["min_sigma"] for row in selected])
            settled = np.array([row["settled"] for row in selected])
            weights = np.array([row["axis_weight"] for row in selected])
            success = [float(np.sum(weights*((sigma >= level) & settled))/np.sum(weights))
                       for level in SIGMA_LEVELS]
            delays = [row["T_settle"]-baseline[row_key(row)]["T_settle"] for row in selected]
            delay_median, delay_max, pairs = finite_summary(delays)
            deviation = finite_summary([row["max_dev_ray_rad"] for row in selected])
            end_return = finite_summary([row["end_return_rad"] for row in selected])
            settle_plan = finite_summary([row["settle_minus_plan"] for row in selected])[0]
            saturation = finite_summary([row["rate_saturation_fraction"] for row in selected])[0]
            clipping = finite_summary([row["null_scale_lt1_frac"] for row in selected])[0]
            denominator = f"{len(selected)}"
            if group == "design" and quick:
                denominator += f" (quick subset; full denominator={FULL_DESIGN_ROWS})"
            print(f"{group} arm={arm}({ARM_NAMES[arm]}) gain={gain:g}: "
                  f"sigma<0.2={np.sum(sigma < rcl.SIGMA_STAR)}/{denominator}; "
                  f"weighted success@0.02/0.1/0.2=" + "/".join(f"{value:.6f}" for value in success)
                  + f"; settle-plan median={settle_plan:.9f} s; "
                  f"settle-arm0 median/max={delay_median:.9f}/{delay_max:.9f} s (finite pairs={pairs}); "
                  f"max_dev_ray median/max={deviation[0]:.9f}/{deviation[1]:.9f} rad; "
                  f"end_return median/max={end_return[0]:.9f}/{end_return[1]:.9f} rad; "
                  f"rate saturation median={saturation:.9f}; null clipping median={clipping:.9f}", flush=True)


def save_figure(rows, histories, path, example_key):
    """Write PNG to path from rows [CSV units], histories [s,h0,rad], example key [ID,deg,ID].

    Return None. Distributions compare main gains within the design cases;
    the three histories show the same prior violating axis/angle/inertia.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    baseline = {row_key(row): row for row in rows if row["arm"] == 0}
    distributions = []
    for arm in ARM_NAMES:
        selected = [row for row in rows if row["arm"] == arm
                    and (arm == 0 or row["gain"] == MAIN_GAIN)
                    and row["inertia_case"] in rcl.DESIGN_CASES]
        distributions.append(([row["min_sigma"] for row in selected],
                              [row["T_settle"]-baseline[row_key(row)]["T_settle"] for row in selected],
                              [row["max_dev_ray_rad"] for row in selected]))
    for index, xlabel in enumerate(("Minimum sigma [h0/rad]", "Settling - arm 0 [s]",
                                    "Maximum center-ray deviation [rad]")):
        values = np.concatenate([np.asarray(data[index]) for data in distributions])
        edges = np.histogram_bin_edges(values[np.isfinite(values)], bins=HIST_BINS)
        for arm, data in zip(ARM_NAMES, distributions):
            values = np.asarray(data[index])
            panels[0, index].hist(values[np.isfinite(values)], bins=edges, histtype="step",
                                  linewidth=1.6, label=f"{arm}: {ARM_NAMES[arm]}")
        panels[0, index].set(xlabel=xlabel, ylabel="Design row count")
        panels[0, index].legend()
    panels[0, 0].axvline(rcl.SIGMA_STAR, color="gray", linestyle="--")
    for arm, (history, row) in histories.items():
        local = history["t"]-row["reconfiguration_time"]
        for index, field in enumerate(("sigma", "momentum", "dev_ray_rad")):
            panels[1, index].plot(local, history[field], label=f"{arm}: {ARM_NAMES[arm]}")
    for panel, ylabel in zip(panels[1], ("sigma_min [h0/rad]", "Momentum norm [h0]",
                                       "Center-ray deviation [rad]")):
        panel.set(xlabel="Time after reconfiguration [s]", ylabel=ylabel)
        panel.axvline(histories[0][1]["maneuver_plan_time"], color="gray", linestyle=":")
        panel.legend()
    panels[1, 0].axhline(rcl.SIGMA_STAR, color="gray", linestyle="--")
    for panel in panels.flat:
        panel.grid(alpha=0.25)
    fig.suptitle(f"T006 Rg null feedback: main gains k=1; example (axis, deg, case)={example_key}\n"
                 f"Arm 0 example min sigma={histories[0][1]['min_sigma']:.6f}; "
                 "dotted line: planned maneuver end")
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


def main():
    """Read --quick [flag], run paired arms, print metrics and write CSV/PNG; return None."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="8 original axes, cases 1/2, 90 deg, main gains")
    args = parser.parse_args()
    started = time.perf_counter()
    print_parameters(args.quick)
    plans, ids, inertias, example_key = select_experiment(args.quick)
    table = center_ray_table(plans, len(ids))
    rows, histories = [], {}
    for arm, gain in arm_settings(args.quick):
        null = None if arm == 0 else dict(mode=ARM_NAMES[arm], gain=gain)
        if arm == 1:
            null["ray_table"] = table
        print(f"Running arm={arm}({ARM_NAMES[arm]}), gain={gain:g}, rows={len(plans)*len(ids)}", flush=True)
        batch = rcl.simulate_batch(plans, ids, inertias, null=null, ray_table=table,
                                   record_example=True)
        for row in batch.rows:
            row.update(arm=arm, gain=gain)
            if row["inertia_case"] == WORST_INERTIA_CASE:
                row["inertia_group"] = "worst10_outside"
        rows.extend(batch.rows)
        if arm == 0 or gain == MAIN_GAIN:
            histories[arm] = batch.history, batch.rows[0]
    print_summary(rows, args.quick)
    suffix = "_quick" if args.quick else ""
    stem = f"{OUTPUT_DATE}_null_feedback{suffix}"
    csv_path = ROOT / "results/data" / f"{stem}.csv"
    figure_path = ROOT / "results/figures" / f"{stem}.png"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_figure(rows, histories, figure_path, example_key)
    print(f"Wrote {csv_path.relative_to(ROOT)} ({len(rows)} rows)")
    print(f"Wrote {figure_path.relative_to(ROOT)}")
    print(f"Elapsed: {time.perf_counter()-started:.3f} s", flush=True)


if __name__ == "__main__":
    main()
