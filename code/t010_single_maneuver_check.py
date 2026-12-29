"""T010: paired single-maneuver beta, parameter-box and starting-rule checks.

Run --quick for the first two T007 axes per stratum, 90 deg and cases 1/2.
Full mode uses the same 48 T007 axes, 90/180 deg and inertia cases 1--6.
Units: momentum [h0=50 N m s], margin [h0/rad], angles [rad], time [s].
Assumptions: the 19-ray cone is a finite sample; strata remain those of the
54.73-deg MP map; gimbal acceleration is unlimited. The closed-loop
constrained law continues outside the member box; its exit is diagnostic.
Only the planning map enforces the box. All existing control constants,
disturbances, reconfiguration and settling definitions remain unchanged.
"""

import argparse
from contextlib import contextmanager
import csv
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

import robust_closed_loop as rcl
from constrained_closed_loop_check import GUO_GAMMAS_DEG, write_csv
from null_feedback_check import experiment_inertias, row_key

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DATE = "20261130"
T007_PATH = ROOT / "results/data/20261129_constrained_closed_loop.csv"
LEGACY_BETA_DEG = 54.73
LEGACY_BETA_RAD = np.deg2rad(LEGACY_BETA_DEG)
BETA_STAR_RAD = np.arccos(1.0/np.sqrt(3.0))
BETA_STAR_DEG = np.rad2deg(BETA_STAR_RAD)
FULL_AXIS_COUNT = 48
QUICK_PER_STRATUM = 2
QUICK_THETA_DEG = (90.0,)
GRADIENT_GAIN = 1.0  # rad/s per unit determinant gradient
REGRESSION_ATOL = 1e-6  # s, h0/rad, rad, respectively
REGRESSION_FIELDS = ("T_settle", "min_sigma_c", "end_return_rad")
ARMS = ("C54R", "N*", "C1*", "C2*", "C3*")
CONSTRAINED_ARMS = ("C54R", "C1*", "C2*", "C3*")
BOX_ARMS = ("C2*", "C3*")
ARM_MAPS = {"C54R": "C54R", "N*": "N*", "C1*": "C1*", "C2*": "C2*", "C3*": "C2*"}
COMPARISONS = (("C1*", "C54R", "Beta effect"), ("C2*", "C1*", "Parameter box"),
               ("C3*", "C2*", "Starting rule"), ("C3*", "N*", "Main comparison"))
INERTIA_GROUPS = (("design (1,3,4,5)", rcl.DESIGN_CASES), ("case 2", (2,)), ("case 6", (6,)))
FIGURE_DPI = 160
HIST_BINS = 16


@contextmanager
def beta_context(beta_rad):
    """Temporarily set kinematic beta [rad]; yield None and restore exact globals on exit.

    BETA_DEG and module defaults are never edited. Assumption: maps and
    simulations run sequentially because these kinematic globals are shared.
    """
    original = rcl.cmg.BETA_RAD, rcl.cmg.C, rcl.cmg.S
    try:
        rcl.cmg.BETA_RAD = beta_rad
        rcl.cmg.C, rcl.cmg.S = np.cos(beta_rad), np.sin(beta_rad)
        yield
    finally:
        rcl.cmg.BETA_RAD, rcl.cmg.C, rcl.cmg.S = original


def read_t007_rows():
    """Read immutable T007 Cg rows; return unique (axis ID, theta [deg], case ID) lookup."""
    with T007_PATH.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["arm"] == "Cg"]
    lookup = {row_key(row): row for row in rows}
    assert len(lookup) == len(rows), "Duplicate T007 Cg tuples."
    return lookup


def select_experiment(quick=False):
    """Return axes [1], global IDs, weights [1], original strata, angles [deg] for mode [bool].

    Assumption: the immutable T007 CSV defines the sample and its ordering.
    Quick retains the first two axes per stratum and renormalizes their
    weights to the original population fractions, without recomputing strata.
    """
    by_axis = {}
    for row in read_t007_rows().values():
        index = int(row["axis_index"])
        if index in by_axis:
            assert (row["stratum"], row["axis_weight"]) == (
                by_axis[index]["stratum"], by_axis[index]["axis_weight"])
        by_axis.setdefault(index, row)
    selected = np.array(list(by_axis), dtype=int)
    assert len(selected) == FULL_AXIS_COUNT
    strata = np.array([by_axis[index]["stratum"] for index in selected])
    weights = np.array([float(by_axis[index]["axis_weight"]) for index in selected])
    assert all(np.count_nonzero(strata == label) == FULL_AXIS_COUNT//2 for label in ("b", "o"))
    axes = rcl.fibonacci_sphere(rcl.N_AXES)[selected]
    np.testing.assert_array_equal(axes, [[float(by_axis[index][f"e_{c}"]) for c in "xyz"]
                                        for index in selected])
    if quick:
        keep = np.concatenate([np.flatnonzero(strata == label)[:QUICK_PER_STRATUM]
                               for label in ("b", "o")])
        weights = np.array([np.sum(weights[strata == strata[index]])/QUICK_PER_STRATUM
                            for index in keep])
        axes, selected, strata = axes[keep], selected[keep], strata[keep]
    return axes, selected, weights, strata, QUICK_THETA_DEG if quick else rcl.THETA_DEG


def make_arm_plans(reach_map, selected, weights, angles, candidate_rule="all"):
    """Return R Plans from a local map, global IDs, weights [1], angles [deg] and rule [str]."""
    return [replace(plan, axis_index=int(selected[plan.axis_index]))
            for plan in rcl.make_plans(reach_map, np.arange(len(selected)), weights, angles,
                                       candidate_rule=candidate_rule) if plan.name == "R"]


def build_experiment(sample):
    """Map a selected sample to four ReachMaps [h0] and five paired Plan lists [rad,s,h0]."""
    axes, selected, weights, strata, angles = sample
    maps, plans = {}, {}
    for arm in ("C54R", "N*", "C1*", "C2*"):
        beta = LEGACY_BETA_RAD if arm == "C54R" else BETA_STAR_RAD
        started = time.perf_counter()
        print(f"Building {arm} map: axes={len(axes)}, beta={np.rad2deg(beta):.10f} deg, "
              f"parameter_box={arm in BOX_ARMS}", flush=True)
        with beta_context(beta):
            reach_map = rcl.compute_reach_map(axes, np.deg2rad(GUO_GAMMAS_DEG),
                steering="mp" if arm == "N*" else "constrained",
                null_gain=GRADIENT_GAIN if arm == "N*" else 0.0, parameter_box=arm in BOX_ARMS)
        # Assumption: beta changes the map, never the original MP sampling strata.
        reach_map.strata = strata.copy()
        maps[arm] = reach_map
        print(f"Map {arm} elapsed={time.perf_counter()-started:.3f} s", flush=True)
    for arm in ARMS:
        plans[arm] = make_arm_plans(maps[ARM_MAPS[arm]], selected, weights, angles,
                                   candidate_rule="nearest" if arm == "C3*" else "all")
    return maps, plans


def nearest_pair_reach(reach_map):
    """Return each axis's maximum robust radius [h0] over its nearest momentum pair in a map."""
    pairs = rcl.nearest_axis_pair(reach_map.directions)
    best = []
    for index, pair in enumerate(pairs):
        gammas = np.deg2rad(rcl.MODE_PAIR_GAMMAS_DEG[int(pair)])
        candidates = np.any(np.abs(rcl.cmg.wrap(reach_map.gammas[:, None]-gammas))
                            <= rcl.MEMBER_GAMMA_ATOL, axis=-1)
        best.append(np.max(reach_map.robust[index, candidates]))
    return np.asarray(best)


def map_rows(maps, plans, selected):
    """Return per-(axis, angle [deg], gamma [deg]) map rows with radii [h0] and chosen gammas [deg]."""
    lookup = {arm: {(plan.axis_index, plan.theta): plan for plan in plans[arm]} for arm in ARMS}
    reach_map = maps["C1*"]
    local = {int(axis_id): index for index, axis_id in enumerate(selected)}
    rows = []
    for plan in plans["C1*"]:
        index = local[plan.axis_index]
        for gamma_index, gamma in enumerate(reach_map.gammas):
            row = dict(axis_index=plan.axis_index, theta_deg=np.rad2deg(plan.theta),
                gamma_deg=np.rad2deg(gamma), beta_deg=BETA_STAR_DEG, stratum=plan.stratum,
                axis_weight=plan.axis_weight, psi_deg=rcl.PSI_DEG, sigma_star=rcl.SIGMA_STAR,
                null_gain=GRADIENT_GAIN,
                **{f"e_{c}": plan.axis[j] for j, c in enumerate("xyz")},
                **{f"d_{c}": reach_map.directions[index, j] for j, c in enumerate("xyz")},
                nearest_pair=int(rcl.nearest_axis_pair(reach_map.directions[index])),
                constrained_r_rob_no_box=float(maps["C1*"].robust[index, gamma_index]),
                constrained_r_rob_box=float(maps["C2*"].robust[index, gamma_index]),
                gradient_null_r_rob=float(maps["N*"].robust[index, gamma_index]),
                C54R_r_rob=float(maps["C54R"].robust[index, gamma_index]))
            row.update({f"{arm.replace('*', '_star')}_gamma_deg":
                        np.rad2deg(lookup[arm][(plan.axis_index, plan.theta)].gamma) for arm in ARMS})
            rows.append(row)
    return rows


def run_arms(plans, arms, case_ids, inertias):
    """Run paired Plan lists for same-beta/law arms and cases/J [kg m2]; return annotated rows.

    Each row keeps all simulate_batch fields. Box checks affect planning
    only; max_member_coordinate [rad] is observed throughout maneuver/tail.
    """
    assert arms == ("C54R",) or arms == ("N*",) or set(arms) <= {"C1*", "C2*", "C3*"}
    beta = LEGACY_BETA_RAD if arms == ("C54R",) else BETA_STAR_RAD
    constrained = arms != ("N*",)
    combined = [plan for arm in arms for plan in plans[arm]]
    labels = [arm for arm in arms for _ in plans[arm] for _ in case_ids]
    print(f"Running {arms}: rows={len(labels)}", flush=True)
    with beta_context(beta):
        batch = rcl.simulate_batch(combined, case_ids, inertias, with_disturbance=True,
            steering="constrained" if constrained else "mp", measure_diagnostics=True,
            null=None if constrained else dict(mode="gradient", gain=GRADIENT_GAIN),
            box_diagnostics=constrained)
    for row, arm in zip(batch.rows, labels):
        margin = min(row["min_sigma"], row["min_sigma_c"]) if constrained else row["min_sigma"]
        row.update(arm=arm, beta_deg=float(np.rad2deg(beta)), parameter_box=arm in BOX_ARMS,
                   candidate_rule="nearest" if arm == "C3*" else "all",
                   steering="constrained" if constrained else "mp",
                   null_gain=0.0 if constrained else GRADIENT_GAIN,
                   effective_fail=bool(margin < rcl.SIGMA_FAIL),
                   margin_violation=bool(margin < rcl.SIGMA_STAR))
        if not constrained:
            row.update(min_sigma_c=None, max_member_coordinate=None)
        if row["inertia_case"] == 6:
            row["inertia_group"] = "worst10_outside"
    return batch.rows


def check_regression(rows):
    """Assert C54R rows match T007 Cg at 1e-6 [s,h0/rad,rad]; return maximum errors by field."""
    previous = read_t007_rows()
    actual = [row for row in rows if row["arm"] == "C54R"]
    assert actual, "No C54R regression rows."
    maximum = {field: 0.0 for field in REGRESSION_FIELDS}
    for row in actual:
        key = row_key(row)
        assert key in previous, f"Missing T007 regression tuple: {key}"
        for field in REGRESSION_FIELDS:
            old, new = float(previous[key][field]), row[field]
            np.testing.assert_allclose(new, old, rtol=0.0, atol=REGRESSION_ATOL,
                                       equal_nan=True, err_msg=f"C54R {key} {field}")
            if np.isfinite(old) and np.isfinite(new):
                maximum[field] = max(maximum[field], abs(new-old))
    print(f"C54R/T007 regression: matched={len(actual)}; maximum absolute errors={maximum}; "
          f"atol={REGRESSION_ATOL}, rtol=0, NaNs paired", flush=True)
    return maximum


def finite_statistics(values):
    """Return finite count [int], median/mean/p90/max [input units] for values [array-like]."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return 0, np.nan, np.nan, np.nan, np.nan
    return len(values), np.median(values), np.mean(values), np.percentile(values, 90), np.max(values)


def settling_differences(rows, left, right):
    """Return paired signed settling differences [s], relative differences [1], total count for arms.

    Assumption: summaries are unweighted and use only pairs where both arms
    settled. Relative difference divides by the right arm's settling time.
    """
    lookup = {arm: {row_key(row): row for row in rows if row["arm"] == arm} for arm in (left, right)}
    assert lookup[left].keys() == lookup[right].keys(), f"Unpaired {left}/{right} rows."
    values = np.array([(row["T_settle"], lookup[right][key]["T_settle"])
                       for key, row in lookup[left].items()])
    finite = np.all(np.isfinite(values), axis=-1)
    difference = values[finite, 0]-values[finite, 1]
    return difference, difference/values[finite, 1], len(values)


def print_summary(maps, plans, rows):
    """Print map radii [h0], grouped counts, settling differences [s,1], box/return metrics [rad]."""
    for label, values in (("C1* nearest pair, no box", nearest_pair_reach(maps["C1*"])),
                           ("C2* nearest pair, box", nearest_pair_reach(maps["C2*"])),
                           ("N* all six", np.max(maps["N*"].robust, axis=-1))):
        print(f"Map beta*: {label}; axes={len(values)}; median={np.median(values):.6f}; "
              f"p10={np.percentile(values, 10):.6f} h0")
    print("Unweighted finite settling summaries; signed absolute difference [s]; "
          "relative=(T_left-T_right)/T_right [1]. Unsettled rows remain in failure counts.")
    for arm in ARMS:
        for label, cases in INERTIA_GROUPS:
            subset = [row for row in rows if row["arm"] == arm and row["inertia_case"] in cases]
            if not subset:
                print(f"{arm} {label}: not run")
                continue
            median = finite_statistics([row["T_settle"] for row in subset])[1]
            print(f"{arm} {label}: cases={sorted({row['inertia_case'] for row in subset})}; "
                  f"n={len(subset)}; effective_fail={sum(row['effective_fail'] for row in subset)}; "
                  f"margin_violation={sum(row['margin_violation'] for row in subset)}; "
                  f"unsettled={sum(not row['settled'] for row in subset)}; T_settle median={median:.9f} s")
    for left, right, label in COMPARISONS:
        absolute, relative, total = settling_differences(rows, left, right)
        for unit, values in (("s", absolute), ("1", relative)):
            count, median, mean, p90, maximum = finite_statistics(values)
            print(f"{left}-{right} ({label}) [{unit}]: finite pairs={count}/{total}; "
                  f"median={median:.9f}; mean={mean:.9f}; p90={p90:.9f}; max={maximum:.9f}")
    c2 = {(plan.axis_index, plan.theta): plan for plan in plans["C2*"]}
    same = sum(abs(rcl.cmg.wrap(plan.gamma-c2[(plan.axis_index, plan.theta)].gamma))
               <= rcl.MEMBER_GAMMA_ATOL for plan in plans["C3*"])
    print(f"C3*/C2* same chosen gamma: {same}/{len(c2)} = {same/len(c2):.9f} (axis/angle plans)")
    for arm in ARMS:
        subset = [row for row in rows if row["arm"] == arm]
        if arm in CONSTRAINED_ARMS:
            exits = sum(row["max_member_coordinate"] >= rcl.PARAMETER_BOX_LIMIT for row in subset)
            print(f"{arm} box exits: {exits}/{len(subset)} rows (max|x| >= pi/2 rad)")
        median = finite_statistics([row["end_return_rad"] for row in subset])[1]
        print(f"{arm} end_return_rad median={median:.9f} rad")


def save_figure(rows, path):
    """Save four paired settling-difference distributions [s] from simulation rows to PNG path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for panel, (left, right, label) in zip(panels.flat, COMPARISONS):
        difference, _, total = settling_differences(rows, left, right)
        panel.hist(difference, bins=HIST_BINS, histtype="stepfilled", alpha=0.7)
        panel.axvline(0.0, color="black", linewidth=0.8)
        panel.set(title=f"{label}: {left} - {right} ({len(difference)}/{total} finite pairs)",
                  xlabel="Settling time difference [s]", ylabel="Paired row count")
        panel.grid(alpha=0.25)
    fig.suptitle("T010 single maneuver; all run inertia cases; unweighted finite pairs")
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


def print_parameters(quick):
    """Print quick/full flag [bool] and all fixed experiment/control parameters with units; return None."""
    print(f"T010 single maneuver; mode={'quick' if quick else 'full'}; date={OUTPUT_DATE}")
    print(f"beta legacy={LEGACY_BETA_DEG} deg; beta*={BETA_STAR_DEG:.10f} deg; "
          f"axes={2*QUICK_PER_STRATUM if quick else FULL_AXIS_COUNT}/{rcl.N_AXES}; "
          f"theta={QUICK_THETA_DEG if quick else rcl.THETA_DEG} deg; "
          f"inertia cases={(1, 2) if quick else (1, 2, 3, 4, 5, 6)}")
    print(f"gamma={GUO_GAMMAS_DEG} deg; psi={rcl.PSI_DEG} deg; rays=19; "
          f"sigma*={rcl.SIGMA_STAR}, sigma_fail={rcl.SIGMA_FAIL} h0/rad; DR={rcl.DR} h0")
    print(f"kappa={rcl.KAPPA}; eta={rcl.ETA}; DT={rcl.DT} s; tail={rcl.SETTLING_TAIL} s; "
          f"settling error={rcl.SETTLING_ERROR_DEG} deg; H0={rcl.H0} N m s")
    print(f"rate limit={rcl.GIMBAL_RATE_MAX} rad/s; torque limit={rcl.TAU_MAX} N m; "
          f"WN={rcl.WN} rad/s; XI={rcl.XI}; SR lambda0={rcl.LAMBDA0}, mu={rcl.MU}; "
          f"gradient gain={GRADIENT_GAIN}; disturbance=True (unchanged)")
    print(f"J0 [kg m2]={rcl.J0.tolist()}; original sampling seed={rcl.RANDOM_SEED}")
    print(f"Arms={ARMS}; C54R=legacy/all/no box; N*=beta*/gradient-null/all; "
          "C1*=beta*/all/no box; C2*=beta*/all/box; C3*=beta*/nearest/box")
    print("Assumptions: 19 sampled cone rays; strata from 54.73-deg MP; no gimbal acceleration limit; "
          "closed-loop box exits are diagnostic only.", flush=True)


def main():
    """Read --quick CLI; write paired maps/rows [CSV units] and figure [s]; return None."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Four T007 axes, 90 deg, cases 1/2.")
    args = parser.parse_args()
    started = time.perf_counter()
    print_parameters(args.quick)
    sample = select_experiment(args.quick)
    print(f"T007 sample IDs ({len(sample[1])}): {sample[1].tolist()}; strata={sample[3].tolist()}", flush=True)
    map_started = time.perf_counter()
    maps, plans = build_experiment(sample)
    map_elapsed = time.perf_counter()-map_started
    ids, inertias, _ = experiment_inertias(args.quick)
    simulation_started = time.perf_counter()
    rows = []
    for arms in (("C54R",), ("N*",), ("C1*", "C2*", "C3*")):
        arm_started = time.perf_counter()
        rows.extend(run_arms(plans, arms, ids, inertias))
        print(f"Simulation {arms} elapsed={time.perf_counter()-arm_started:.3f} s", flush=True)
    simulation_elapsed = time.perf_counter()-simulation_started
    check_regression(rows)
    print_summary(maps, plans, rows)
    suffix = "_quick" if args.quick else ""
    paths = (ROOT / f"results/data/{OUTPUT_DATE}_t010_maps{suffix}.csv",
             ROOT / f"results/data/{OUTPUT_DATE}_t010_closed_loop{suffix}.csv",
             ROOT / f"results/figures/{OUTPUT_DATE}_t010{suffix}.png")
    write_csv(paths[0], map_rows(maps, plans, sample[1]))
    write_csv(paths[1], rows)
    save_figure(rows, paths[2])
    elapsed = time.perf_counter()-started
    print(f"Outputs: {[str(path.relative_to(ROOT)) for path in paths]}")
    print(f"Elapsed: total={elapsed:.3f} s; maps/plans={map_elapsed:.3f} s; "
          f"simulations={simulation_elapsed:.3f} s", flush=True)
    if args.quick:
        axis_factor = FULL_AXIS_COUNT/len(sample[1])
        row_factor = axis_factor*len(rcl.THETA_DEG)/len(sample[4])*len(experiment_inertias()[0])/len(ids)
        estimate = map_elapsed*axis_factor + simulation_elapsed*row_factor
        print(f"Full runtime extrapolation: maps x{axis_factor:g} + simulation rows x{row_factor:g} "
              f"= {estimate:.3f} s ({estimate/60.0:.3f} min); approximate, batching and longer "
              "180-deg horizons are not modeled. Full mode was not run.", flush=True)


if __name__ == "__main__":
    main()
