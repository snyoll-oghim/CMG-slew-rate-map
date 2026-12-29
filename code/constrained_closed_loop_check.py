"""T007: Kurokawa constrained steering and Guo-mode closed-loop comparisons.

Run --quick for eight original T005 axes, 90 deg, inertia cases 1/2 and
all four arms, plus the three separate scenario-G arms. The full experiment
uses the 200-axis maps, original 48-axis sample, 90/180 deg and cases 1--6.
Assumptions: the robust map is a finite 19-ray quasi-static approximation;
no gimbal acceleration limit; open-loop zero-H reconfiguration; constrained
damping borrows the existing SR form (the original Kurokawa law is undamped).
All planning, controller, rate and time-step constants are reused unchanged.
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

import robust_closed_loop as rcl
from null_feedback_check import (baseline_rows, experiment_inertias, finite_summary,
                                 row_key)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DATE = "20261129"
GUO_GAMMAS_DEG = (-180.0, -120.0, -60.0, 0.0, 60.0, 120.0)
N_AXES = 200
QUICK_PER_STRATUM = 4
QUICK_THETA_DEG = (90.0,)
SIGMA_LEVELS = (0.02, 0.1, 0.2)  # h0/rad
GRADIENT_GAIN = 1.0  # rad/s per unit determinant gradient
ARMS = ("Rg", "RgN", "Cg", "C0")
STEERING = {"Rg": "mp", "RgN": "mp", "Cg": "constrained", "C0": "constrained",
            "GC-I": "constrained", "GC-N": "constrained", "GRgN": "mp"}
SCENARIO_ARMS = ("GC-I", "GC-N", "GRgN")
SCENARIO_AXIS = np.array([0.6066, 0.5210, 0.6005])
SCENARIO_AXIS /= np.linalg.norm(SCENARIO_AXIS)
SCENARIO_THETA_DEG = 57.30
SCENARIO_R_CAP = 1.875  # h0; deliberately no KAPPA
SCENARIO_AXIS_INDEX = -1  # Separate scenario, outside the Fibonacci population.
SCENARIO_CASE = 2
FIGURE_DPI = 160
HIST_BINS = 16


def select_experiment(quick=False):
    """Return paired MP/C maps, global axis IDs, weights [1], angles [deg].

    Input quick [bool] restricts six-mode maps to eight sampled axes. Its
    200-axis gamma=0 MP map still reproduces the full T005 strata/sample.
    Assumption: quick uses the first four sampled axes per original stratum,
    with weights renormalized to those strata's original population fractions.
    """
    axes = rcl.fibonacci_sphere(N_AXES)
    gammas = np.deg2rad(GUO_GAMMAS_DEG)
    print("Building MP population strata and paired Guo maps.", flush=True)
    population = rcl.compute_reach_map(axes, np.array([0.0]) if quick else gammas)
    selected, weights = rcl.select_targets(population)
    previous = list(dict.fromkeys(int(row["axis_index"]) for row in baseline_rows()))
    matches = selected.tolist() == previous
    print(f"selected axes ({len(selected)}, seed={rcl.RANDOM_SEED}): {selected.tolist()}")
    print(f"Previous T005 Rg axis IDs/order match: {matches}", flush=True)
    if not matches:
        raise RuntimeError("The fixed T005 axis sample did not reproduce.")
    if quick:
        selected = np.concatenate([selected[population.strata[selected] == label][:QUICK_PER_STRATUM]
                                   for label in ("b", "o")])
        weights = np.array([np.mean(population.strata == population.strata[index])
                            / np.sum(population.strata[selected] == population.strata[index])
                            for index in selected])
        mp_map = rcl.compute_reach_map(axes[selected], gammas)
    else:
        mp_map = population
    constrained_map = rcl.compute_reach_map(mp_map.axes, gammas, steering="constrained")
    np.testing.assert_array_equal(mp_map.strata, constrained_map.strata)
    print(f"Run axes ({len(selected)}): {selected.tolist()}", flush=True)
    return mp_map, constrained_map, selected, weights, QUICK_THETA_DEG if quick else rcl.THETA_DEG


def arm_plans(mp_map, constrained_map, selected, weights, angles, quick=False):
    """Map paired ReachMaps, IDs, weights [1], angles [deg], quick flag to arm Plan lists.

    Rg/RgN share MP-R plans; Cg uses constrained-R and C0 constrained-D0.
    All arms use identical original MP strata and axis weights.
    """
    local = np.arange(len(selected)) if quick else selected
    mp = rcl.make_plans(mp_map, local, weights, angles)
    constrained = rcl.make_plans(constrained_map, local, weights, angles)
    plans = {}
    for arm in ARMS:
        source, name = (mp, "R") if arm in ("Rg", "RgN") else (constrained, "D0" if arm == "C0" else "R")
        plans[arm] = [replace(plan, name="Rg" if arm in ("Rg", "RgN") else plan.name,
                             axis_index=int(selected[plan.axis_index]) if quick else plan.axis_index)
                      for plan in source if plan.name == name]
    return plans


def reach_rows(mp_map, constrained_map, axis_ids):
    """Return per-axis map rows from paired maps and global IDs: radii [h0], gamma [deg]."""
    mp_rows, c_rows = rcl.reach_rows(mp_map), rcl.reach_rows(constrained_map)
    rows = []
    for index, (mp, constrained) in enumerate(zip(mp_rows, c_rows)):
        rows.append(dict(axis_index=int(axis_ids[index]), e_x=mp["e_x"], e_y=mp["e_y"], e_z=mp["e_z"],
                         ehat_x=mp["ehat_x"], ehat_y=mp["ehat_y"], ehat_z=mp["ehat_z"],
                         stratum=mp["stratum"], psi_deg=rcl.PSI_DEG, sigma_star=rcl.SIGMA_STAR,
                         mp_r_rob_max=mp["r_rob_best_gamma"], mp_gamma_deg=mp["best_gamma_deg"],
                         constrained_r_rob_max=constrained["r_rob_best_gamma"],
                         constrained_gamma_deg=constrained["best_gamma_deg"],
                         constrained_r_rob_gamma0=constrained["r_rob_delta0"]))
    return rows


def print_map_summary(mp_map, constrained_map):
    """Print paired map median/p10 radii [h0] and constrained/MP ratios [1]; return None."""
    mp = np.max(mp_map.robust, axis=-1)
    constrained = np.max(constrained_map.robust, axis=-1)
    for name, values in (("MP Guo best", mp), ("constrained Guo best", constrained),
                          ("paired constrained/MP", constrained/mp)):
        print(f"Map ({len(mp)} axes) {name}: median={np.median(values):.6f}, "
              f"p10={np.percentile(values, 10):.6f} "
              f"{'[1]' if name.startswith('paired') else '[h0]'}", flush=True)
    print(f"Map statistic ratios constrained/MP: median={np.median(constrained)/np.median(mp):.6f}; "
          f"p10={np.percentile(constrained, 10)/np.percentile(mp, 10):.6f}", flush=True)


def scenario_plans():
    """Return G arm Plan dict [rad,s,h0] for the fixed axis, 57.30 deg and 1.875 h0 cap.

    Assumption: all three G arms follow the same MP gamma=0 reference, with
    ETA unchanged and no KAPPA or constrained-reach clipping. Otherwise the
    constrained fold could be avoided by shortening the prescribed excitation.
    GC-N maximizes the constrained robust radius among the six Guo candidates;
    minimum wrapped travel breaks a tie. Other G arms start at gamma=0.
    """
    gammas = np.deg2rad(GUO_GAMMAS_DEG)
    mp_map = rcl.compute_reach_map(SCENARIO_AXIS[None], gammas)
    c_map = rcl.compute_reach_map(SCENARIO_AXIS[None], gammas, steering="constrained")
    zero = int(np.flatnonzero(gammas == 0.0)[0])
    travel = np.abs(rcl.cmg.wrap(gammas))/rcl.GIMBAL_RATE_MAX
    best = int(np.lexsort((travel, -c_map.robust[0]))[0])
    if mp_map.center.r_reach[0, zero] < SCENARIO_R_CAP:
        raise RuntimeError("Scenario G MP reference cannot reach the fixed 1.875 h0 cap.")
    reference = rcl.plan_reference(mp_map.center.radii, mp_map.center.rdot_max[0, zero],
                                   mp_map.inertia[0], np.deg2rad(SCENARIO_THETA_DEG), SCENARIO_R_CAP)
    plans = {}
    for arm in SCENARIO_ARMS:
        index = best if arm == "GC-N" else zero
        reach_map = mp_map if arm == "GRgN" else c_map
        plans[arm] = rcl.Plan(SCENARIO_AXIS_INDEX, SCENARIO_AXIS.copy(), reference.theta, arm,
                              float(rcl.cmg.wrap(gammas[index])), float(reach_map.robust[0, index]),
                              SCENARIO_R_CAP, SCENARIO_R_CAP, float(travel[index]), reference,
                              "G", 1.0)
    print(f"G: GC-N gamma={np.rad2deg(plans['GC-N'].gamma):.6f} deg; "
          f"constrained r_rob={plans['GC-N'].robust_radius:.6f} h0; "
          f"common reference peak={reference.peak:.6f} h0, duration={reference.duration:.9f} s",
          flush=True)
    return plans


def run_arm(arm, plans, ids, inertias, scenario=False):
    """Run plans x cases [kg m2] for arm [label]; return SimulationBatch [CSV units].

    scenario [bool] records one history and the effective G kappa=1 metadata.
    Time-below-margin and invariant diagnostics exclude reconfiguration;
    t_fold uses the first RK-stage/endpoint crossing, in absolute seconds.
    """
    steering = STEERING[arm]
    null = dict(mode="gradient", gain=GRADIENT_GAIN) if arm in ("RgN", "GRgN") else None
    print(f"Running {arm}: steering={steering}, rows={len(plans)*len(ids)}", flush=True)
    batch = rcl.simulate_batch(plans, ids, inertias, with_disturbance=True,
                               record_example=scenario, null=null, steering=steering,
                               measure_diagnostics=True)
    for row in batch.rows:
        row.update(arm=arm, steering=steering)
        for field in ("min_sigma_c", "constraint_drift_max", "time_sigma_c_lt_0p2"):
            row.setdefault(field, None)
        if scenario:
            row.setdefault("t_fold", None)
            row["kappa"] = 1.0
            row["inertia_group"] = "scenario_G"
        else:
            row.pop("t_fold", None)
            if row["inertia_case"] == 6:
                row["inertia_group"] = "worst10_outside"
    return batch


def print_summary(rows):
    """Print arm summaries for design/case2/case6 rows [s,N m,rad,h0/rad]; return None.

    Success alone is stratum-weighted. Medians/maxima use finite rows/pairs;
    missing settling times are excluded from time summaries and counted.
    """
    baseline = {row_key(row): row for row in rows if row["arm"] == "Rg"}
    for group, cases in (("design (1,3,4,5)", rcl.DESIGN_CASES), ("case 2 (Guo)", (2,)),
                          ("case 6 (worst 10%)", (6,))):
        subset = [row for row in rows if row["inertia_case"] in cases]
        if not subset:
            print(f"{group}: not run in --quick")
            continue
        print(f"{group}: executed cases={sorted({row['inertia_case'] for row in subset})}")
        for arm in ARMS:
            selected = [row for row in subset if row["arm"] == arm]
            sigma = np.array([row["min_sigma"] for row in selected])
            settled = np.array([row["settled"] for row in selected])
            weights = np.array([row["axis_weight"] for row in selected])
            success = [float(np.average((sigma >= level) & settled, weights=weights)) for level in SIGMA_LEVELS]
            delay = finite_summary([row["T_settle"]-baseline[row_key(row)]["T_settle"] for row in selected])
            settle_plan = finite_summary([row["settle_minus_plan"] for row in selected])
            torque = finite_summary([row["max_torque_error"] for row in selected])
            end_return = finite_summary([row["end_return_rad"] for row in selected])
            saturation = np.median([row["rate_saturation_fraction"] for row in selected])
            margins = [row["min_sigma_c"] for row in selected if row["min_sigma_c"] is not None]
            margin_text = f"{np.median(margins):.9f}/{np.min(margins):.9f}" if margins else "N/A"
            print(f"{arm}: sigma<0.2={np.sum(sigma < rcl.SIGMA_STAR)}/{len(selected)}; "
                  "weighted success@0.02/0.1/0.2=" + "/".join(f"{value:.6f}" for value in success)
                  + f"; settle-plan median={settle_plan[0]:.9f} s (finite={settle_plan[2]}); "
                  f"settle-Rg median/max={delay[0]:.9f}/{delay[1]:.9f} s (finite pairs={delay[2]}); "
                  f"max torque error median/max={torque[0]:.9f}/{torque[1]:.9f} N m; "
                  f"rate saturation median={saturation:.9f}; "
                  f"end_return median/max={end_return[0]:.9f}/{end_return[1]:.9f} rad; "
                  f"min sigma_c median/min={margin_text} h0/rad", flush=True)


def scenario_history_rows(arm, batch):
    """Return one arm's sampled history rows: absolute t [s], sigma [h0/rad], H [h0], error [N m]."""
    history = batch.history
    return [dict(arm=arm, steering=STEERING[arm], t=float(t), sigma=float(history["sigma"][index]),
                 sigma_c=float(history["sigma_c"][index]) if "sigma_c" in history else None,
                 momentum=float(history["momentum"][index]), torque_error=float(history["torque_error"][index]))
            for index, t in enumerate(history["t"])]


def write_csv(path, rows):
    """Write row dictionaries [producer's units] to path [Path] with a union schema; return None."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_figure(rows, path):
    """Write four design-case arm distributions [h0/rad,s,N m,rad] to PNG path; return None."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    baseline = {row_key(row): row for row in rows if row["arm"] == "Rg"}
    data = {}
    for arm in ARMS:
        subset = [row for row in rows if row["arm"] == arm and row["inertia_case"] in rcl.DESIGN_CASES]
        data[arm] = ([row["min_sigma"] for row in subset],
                     [row["T_settle"]-baseline[row_key(row)]["T_settle"] for row in subset],
                     [row["max_torque_error"] for row in subset],
                     [row["end_return_rad"] for row in subset])
    fig, panels = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    labels = ("Minimum sigma(A) [h0/rad]", "Settling - Rg [s]",
              "Maximum torque error [N m]", "End return [rad]")
    for index, (panel, label) in enumerate(zip(panels.flat, labels)):
        all_values = np.concatenate([np.asarray(data[arm][index]) for arm in ARMS])
        edges = np.histogram_bin_edges(all_values[np.isfinite(all_values)], bins=HIST_BINS)
        for arm in ARMS:
            values = np.asarray(data[arm][index])
            panel.hist(values[np.isfinite(values)], bins=edges, histtype="step", linewidth=1.6, label=arm)
        panel.set(xlabel=label, ylabel="Design row count")
        panel.grid(alpha=0.25)
        panel.legend()
    panels[0, 0].axvline(rcl.SIGMA_STAR, color="gray", linestyle="--")
    cases = sorted({row["inertia_case"] for row in rows if row["inertia_case"] in rcl.DESIGN_CASES})
    fig.suptitle(f"T007 constrained steering; design cases run: {cases}; finite settling pairs only")
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


def print_parameters(quick):
    """Print mode [bool] and fixed experiment parameters with units; return None."""
    print(f"T007 constrained steering; mode={'quick' if quick else 'full'}; date={OUTPUT_DATE}")
    print(f"Population axes={N_AXES}; paired-map axes={'8 sampled' if quick else N_AXES}; "
          f"Guo gamma={GUO_GAMMAS_DEG} deg; psi={rcl.PSI_DEG} deg; sigma*={rcl.SIGMA_STAR} h0/rad")
    print(f"Sample axes={2*QUICK_PER_STRATUM if quick else 2*rcl.TARGETS_PER_STRATUM}; "
          f"theta={QUICK_THETA_DEG if quick else rcl.THETA_DEG} deg; "
          f"cases={(1, 2) if quick else (1, 2, 3, 4, 5, 6)}; arms={ARMS}; seed={rcl.RANDOM_SEED}")
    print(f"kappa={rcl.KAPPA}; eta={rcl.ETA}; WN={rcl.WN} rad/s; XI={rcl.XI}; "
          f"SR lambda0={rcl.LAMBDA0}; mu={rcl.MU}; DT={rcl.DT} s; tail={rcl.SETTLING_TAIL} s")
    print(f"DR={rcl.DR} h0; R_MAX={rcl.R_MAX} h0; h0={rcl.H0} N m s; "
          f"gimbal limit={rcl.GIMBAL_RATE_MAX} rad/s; gradient gain={GRADIENT_GAIN}")
    print(f"J0 [kg m2]=\n{rcl.J0}")
    print(f"G: axis={SCENARIO_AXIS.tolist()}; theta={SCENARIO_THETA_DEG} deg; "
          f"Jtrue=J0+DELTA_J_GUO; r_cap={SCENARIO_R_CAP} h0, no kappa; arms={SCENARIO_ARMS}")
    print("G assumptions: code J0 replaces Guo diag(1790,2040,1830) kg m2; code PD and a common "
          "MP gamma=0 reference replace Guo's controller/trajectory. GC-N selects the best of six modes.")
    print("Assumptions: 19-ray quasi-static map; no gimbal acceleration limit; open-loop reconfiguration; "
          "constrained SR-form damping (original Kurokawa is undamped). Disturbance is enabled for all arms.")
    print("Quick includes RgN as well as the three original arms. Constraint drift starts after "
          "reconfiguration; all minima include RK stages/endpoints. Threshold times use RK4 quadrature; "
          "G history uses the existing 0.1 s sampling plus final endpoint. "
          "Only success rates are stratum-weighted; finite time-pair counts are reported.", flush=True)


def main():
    """Parse --quick [flag], run paired experiments, write four CSVs/one PNG; return None."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="8 T005 axes, 90 deg, cases 1/2, four arms plus G")
    args = parser.parse_args()
    started = time.perf_counter()
    print_parameters(args.quick)
    mp_map, c_map, selected, weights, angles = select_experiment(args.quick)
    print_map_summary(mp_map, c_map)
    plans = arm_plans(mp_map, c_map, selected, weights, angles, args.quick)
    ids, inertias, perturbation = experiment_inertias(args.quick)
    print(f"Case 6 construction: ||Delta J||_F/||J0||_F={np.linalg.norm(perturbation)/np.linalg.norm(rcl.J0):.12f}",
          flush=True)
    rows = []
    for arm in ARMS:
        rows.extend(run_arm(arm, plans[arm], ids, inertias).rows)
    print_summary(rows)
    g_plans = scenario_plans()
    g_rows, g_history = [], []
    for arm in SCENARIO_ARMS:
        batch = run_arm(arm, [g_plans[arm]], np.array([SCENARIO_CASE]),
                        (rcl.J0+rcl.DELTA_J_GUO)[None], scenario=True)
        g_rows.extend(batch.rows)
        g_history.extend(scenario_history_rows(arm, batch))
        row = batch.rows[0]
        print(f"G {arm}: min_sigma={row['min_sigma']:.9f}; min_sigma_c={row['min_sigma_c']}; "
              f"T_settle={row['T_settle']:.9f} s; peak={row['peak_momentum']:.9f} h0; "
              f"max_torque_error={row['max_torque_error']:.9f} N m; "
              f"constraint_drift_max={row['constraint_drift_max']}; t_fold={row['t_fold']} s", flush=True)
    suffix = "_quick" if args.quick else ""
    map_ids = selected if args.quick else np.arange(N_AXES)
    for name, output_rows in (("reach_map", reach_rows(mp_map, c_map, map_ids)), ("closed_loop", rows),
                               ("scenario_g", g_rows), ("scenario_g_history", g_history)):
        path = ROOT / "results/data" / f"{OUTPUT_DATE}_constrained_{name}{suffix}.csv"
        write_csv(path, output_rows)
        print(f"Wrote {path.relative_to(ROOT)} ({len(output_rows)} rows)")
    figure = ROOT / "results/figures" / f"{OUTPUT_DATE}_constrained_closed_loop{suffix}.png"
    save_figure(rows, figure)
    print(f"Wrote {figure.relative_to(ROOT)}")
    print(f"Elapsed: {time.perf_counter()-started:.3f} s", flush=True)


if __name__ == "__main__":
    main()
