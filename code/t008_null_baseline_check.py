"""T008: gradient-null planning baseline and the Guo G direction family.

Run --quick for eight T007 axes, 90 deg, cases 1/2, and four G axes,
57.30 deg, case 2, including the two fixed T007 regressions. Full mode
uses 200 map axes, the original 48-axis sample and 24 G axes in total.
Units: radii [h0], gimbals [rad], time [s], torque [N m], inertia [kg m2].
Assumptions: a finite 19-ray cone; gradient-null quasi-static conversion at
maximum MP radial speed; a common nearest-pair MP reference for all G arms;
instantaneous gimbal-rate tracking without acceleration limits. T007 Cg
and RgN comparison rows are read unchanged and never simulated here.
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

import constrained_closed_loop_check as t007
import robust_closed_loop as rcl
from null_feedback_check import baseline_rows, experiment_inertias, row_key

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DATE = "20261129"
T007_CLOSED_LOOP_PATH = ROOT / "results/data/20261129_constrained_closed_loop.csv"
T007_MAP_PATH = ROOT / "results/data/20261129_constrained_reach_map.csv"
GUO_GAMMAS_DEG = t007.GUO_GAMMAS_DEG
GRADIENT_GAIN = 1.0  # rad/s per unit determinant gradient
N_AXES = 200
QUICK_PER_STRATUM = 4
QUICK_A_THETA_DEG = (90.0,)
G_POOL_SIZE = 2000
G_AXIS_COUNT = 24  # Includes Case V as the first axis.
QUICK_G_AXIS_COUNT = 4
G_THETA_DEG = (57.30, 120.0)
QUICK_G_THETA_DEG = (57.30,)
G_CASE_IDS = (1, 2)
QUICK_G_CASE_IDS = (2,)
G_R_CAP = 1.875  # h0; no KAPPA for G references
G_ARMS = ("C-T1", "C-N", "N-T1", "N-N")
G_LAWS = {"C-T1": "constrained", "C-N": "constrained", "N-T1": "null", "N-N": "null"}
G_RULES = {"C-T1": "T1", "C-N": "N", "N-T1": "T1", "N-N": "N"}
G_COMPARISONS = (("C-N", "C-T1"), ("N-N", "N-T1"), ("C-N", "N-N"), ("C-T1", "N-T1"))
REGRESSION_ARMS = ("GC-I", "GC-N")
REGRESSION_GAMMAS_DEG = (0.0, 60.0)
FIGURE_DPI = 160
HIST_BINS = 16
BAR_WIDTH = 0.36
GAMMA_EQUAL_ATOL = 1e-12  # rad; only compares wrapped angle representations


def read_t007_rows():
    """Read immutable T007 CSV; return Cg/RgN dictionaries keyed by (axis, deg, case)."""
    with T007_CLOSED_LOOP_PATH.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["arm"] in ("Cg", "RgN")]
    lookup = {arm: {} for arm in ("Cg", "RgN")}
    for row in rows:
        key = row_key(row)
        if key in lookup[row["arm"]]:
            raise ValueError(f"Duplicate T007 {row['arm']} key: {key}")
        lookup[row["arm"]][key] = row
    return lookup


def select_experiment(quick=False):
    """Map quick [bool] to null ReachMap, global IDs, weights [1], and angles [deg].

    Assumption: reproduce T007's MP gamma=0 population strata and fixed seed,
    then take its first four sampled axes per stratum in quick mode. Only the
    new planning map changes; the population and sample remain MP-based.
    """
    axes = rcl.fibonacci_sphere(N_AXES)
    population = rcl.compute_reach_map(axes, np.array([0.0]))
    selected, weights = rcl.select_targets(population)
    old = read_t007_rows()
    t005_ids = list(dict.fromkeys(int(row["axis_index"]) for row in baseline_rows()))
    matches = {arm: selected.tolist() == list(dict.fromkeys(key[0] for key in rows))
               for arm, rows in old.items()}
    print(f"A selected axes ({len(selected)}, seed={rcl.RANDOM_SEED}): {selected.tolist()}")
    print(f"T005 axis IDs/order match: {selected.tolist() == t005_ids}; T007 match: {matches}", flush=True)
    if selected.tolist() != t005_ids or not all(matches.values()):
        raise RuntimeError("The fixed T005/T007 axis sample did not reproduce.")
    if quick:
        selected = np.concatenate([selected[population.strata[selected] == label][:QUICK_PER_STRATUM]
                                   for label in ("b", "o")])
        weights = np.array([np.mean(population.strata == population.strata[index])
                            / np.sum(population.strata[selected] == population.strata[index])
                            for index in selected])
    print(f"A run axes ({len(selected)}): {selected.tolist()}", flush=True)
    null_map = rcl.compute_reach_map(axes[selected] if quick else axes,
                                     np.deg2rad(GUO_GAMMAS_DEG), null_gain=GRADIENT_GAIN)
    expected_strata = population.strata[selected] if quick else population.strata
    np.testing.assert_array_equal(null_map.strata, expected_strata)
    return null_map, selected, weights, QUICK_A_THETA_DEG if quick else rcl.THETA_DEG


def rgn2_plans(null_map, selected, weights, angles, quick=False):
    """Return RgN2 Plans from null map, global IDs, weights [1], angles [deg], quick flag."""
    local = np.arange(len(selected)) if quick else selected
    return [replace(plan, name="R", axis_index=int(selected[plan.axis_index]) if quick else plan.axis_index)
            for plan in rcl.make_plans(null_map, local, weights, angles) if plan.name == "R"]


def null_map_rows(null_map, axis_ids):
    """Return per-axis CSV rows: six null radii/max [h0], gamma [deg], T007 MP/C maxima [h0]."""
    with T007_MAP_PATH.open(newline="") as stream:
        previous = {int(row["axis_index"]): row for row in csv.DictReader(stream)}
    travel = np.abs(rcl.cmg.wrap(null_map.gammas))
    rows = []
    for index, axis_id in enumerate(axis_ids):
        old = previous[int(axis_id)]
        np.testing.assert_array_equal(null_map.axes[index], [float(old[f"e_{c}"]) for c in "xyz"])
        if (float(old["psi_deg"]), float(old["sigma_star"])) != (null_map.psi_deg, null_map.sigma_star):
            raise ValueError("T007 map parameters differ from the requested comparison.")
        radii = null_map.robust[index]
        best = int(np.lexsort((travel, -radii))[0])
        row = dict(axis_index=int(axis_id), **{f"e_{c}": null_map.axes[index, j] for j, c in enumerate("xyz")},
                   **{f"ehat_{c}": null_map.directions[index, j] for j, c in enumerate("xyz")},
                   stratum=null_map.strata[index], psi_deg=null_map.psi_deg, sigma_star=null_map.sigma_star,
                   null_gain=GRADIENT_GAIN)
        row.update({f"null_r_rob_gamma_{int(gamma)}_deg": float(radius)
                    for gamma, radius in zip(GUO_GAMMAS_DEG, radii)})
        row.update(null_r_rob_max=float(radii[best]), null_gamma_deg=GUO_GAMMAS_DEG[best],
                   mp_r_rob_max=float(old["mp_r_rob_max"]),
                   constrained_r_rob_max=float(old["constrained_r_rob_max"]))
        rows.append(row)
    return rows


def print_map_summary(rows):
    """Print paired map median/p10 radii [h0] from map CSV rows; return None."""
    for field in ("null_r_rob_max", "mp_r_rob_max", "constrained_r_rob_max"):
        values = np.array([row[field] for row in rows])
        print(f"A map ({len(rows)} axes) {field}: median={np.median(values):.6f}, "
              f"p10={np.percentile(values, 10):.6f} h0", flush=True)


def run_rgn2(plans, case_ids, inertias):
    """Run RgN2 Plans x case IDs/J [kg m2]; return SimulationBatch with paired T007 columns.

    Settling differences use finite pairs only. Relative difference is
    (T_Cg - T_RgN2)/T_RgN2 [1]; the difference in seconds retains its sign.
    """
    print(f"Running A RgN2: rows={len(plans)*len(case_ids)}", flush=True)
    batch = rcl.simulate_batch(plans, case_ids, inertias, with_disturbance=True,
                               null=dict(mode="gradient", gain=GRADIENT_GAIN), steering="mp",
                               measure_diagnostics=True)
    old = read_t007_rows()
    for row in batch.rows:
        row.update(arm="RgN2", steering="mp", null_gain=GRADIENT_GAIN,
                   min_sigma_c=None, constraint_drift_max=None, time_sigma_c_lt_0p2=None)
        if row["inertia_case"] == 6:
            row["inertia_group"] = "worst10_outside"
        for arm in ("Cg", "RgN"):
            previous = old[arm][row_key(row)]
            for field in ("T_settle", "min_sigma", "max_torque_error", "gamma_deg"):
                row[f"{arm}_{field}"] = float(previous[field])
            difference = row[f"{arm}_T_settle"]-row["T_settle"]
            row[f"{arm}_minus_RgN2_settle_s"] = difference
            row[f"{arm}_minus_RgN2_settle_relative"] = difference/row["T_settle"]
    return batch


def finite_statistics(values):
    """Map values [input units] to finite count [int], median/mean/p90/max [same units]."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return 0, np.nan, np.nan, np.nan, np.nan
    return len(values), np.median(values), np.mean(values), np.percentile(values, 90), np.max(values)


def print_a_summary(rows):
    """Print A failures [counts] and paired settling differences [s,1] for simulation rows."""
    print("A failure/0.2 violation use sigma_min(A); times are unweighted finite pairs; "
          "relative=(T_baseline-T_RgN2)/T_RgN2.")
    for label, cases in (("design (1,3,4,5)", rcl.DESIGN_CASES), ("case 2", (2,)), ("case 6", (6,))):
        subset = [row for row in rows if row["inertia_case"] in cases]
        if not subset:
            print(f"A {label}: not run in --quick")
            continue
        failed = {row_key(row) for row in subset if row["min_sigma"] < rcl.SIGMA_FAIL}
        cg_failed = {row_key(row) for row in subset if row["Cg_min_sigma"] < rcl.SIGMA_FAIL}
        violations = sum(row["min_sigma"] < rcl.SIGMA_STAR for row in subset)
        print(f"A {label}: cases={sorted({row['inertia_case'] for row in subset})}; n={len(subset)}; "
              f"RgN2 failures={len(failed)}; sigma<0.2={violations}; "
              f"unsettled={sum(not row['settled'] for row in subset)}; "
              f"Cg failures={len(cg_failed)}; Cg failures subset RgN2 failures={cg_failed <= failed}")
        for arm in ("Cg", "RgN"):
            if arm == "RgN":
                print(f"  T007 RgN failures={sum(row['RgN_min_sigma'] < rcl.SIGMA_FAIL for row in subset)}; "
                      f"sigma<0.2={sum(row['RgN_min_sigma'] < rcl.SIGMA_STAR for row in subset)}")
            for suffix, unit in (("s", "s"), ("relative", "1")):
                count, median, mean, p90, maximum = finite_statistics(
                    [row[f"{arm}_minus_RgN2_settle_{suffix}"] for row in subset])
                print(f"  {arm}-RgN2 [{unit}]: finite pairs={count}/{len(subset)}; "
                      f"median={median:.9f}; mean={mean:.9f}; p90={p90:.9f}; max={maximum:.9f}", flush=True)


def select_g_axes(quick=False):
    """Return G unit rotation axes (n,3) [1] and source Fibonacci IDs (n,) [int].

    Assumption: 24 total axes include Case V first (ID -1). Among northern
    Fibonacci rotation axes, compare rules on nominal -J0 e momentum rays,
    sort eligible source IDs, and select 23 evenly spaced positions. Quick
    takes four evenly spaced positions of this same 24-axis family.
    """
    pool = rcl.fibonacci_sphere(G_POOL_SIZE)
    directions, _ = rcl.momentum_directions(pool)
    eligible = np.sort(np.flatnonzero((pool[:, 2] > 0.0)
                                      & (rcl.guo_table1_pair(directions) != rcl.nearest_axis_pair(directions))))
    if len(eligible) < G_AXIS_COUNT-1:
        raise RuntimeError("Too few distinct G rule-disagreement axes.")
    selected = eligible[np.linspace(0, len(eligible)-1, G_AXIS_COUNT-1, dtype=int)]
    axes = np.vstack((t007.SCENARIO_AXIS, pool[selected]))
    source_ids = np.r_[t007.SCENARIO_AXIS_INDEX, selected]
    if quick:
        keep = np.linspace(0, G_AXIS_COUNT-1, QUICK_G_AXIS_COUNT, dtype=int)
        axes, source_ids = axes[keep], source_ids[keep]
    return axes, source_ids


def pair_gamma_index(reach_map, axis_index, pair):
    """Return gamma index [int] maximizing pair radius [h0] in a map for axis/pair IDs.

    Assumption: ties use minimum wrapped gamma travel [rad], then the pair's
    listed order. This is deterministic and matches the existing travel rule.
    """
    candidates = rcl.MODE_PAIR_GAMMAS_DEG[int(pair)]
    indices = np.array([GUO_GAMMAS_DEG.index(float(gamma)) for gamma in candidates])
    travel = np.abs(rcl.cmg.wrap(reach_map.gammas[indices]))
    return int(indices[np.lexsort((travel, -reach_map.robust[axis_index, indices]))[0]])


def g_family_plans(quick=False):
    """Return arm Plan lists and per-(axis ID,theta [deg]) metadata for quick/full G.

    All four arms share one Reference object for each axis/angle, chosen from
    the nearest pair's largest MP robust radius. Its center profile is clipped
    only at min(1.875 h0, center reach); ETA is unchanged and KAPPA is omitted.
    Case V uses the same nominal momentum_directions convention as T007.
    """
    axes, source_ids = select_g_axes(quick)
    gammas = np.deg2rad(GUO_GAMMAS_DEG)
    directions, _ = rcl.momentum_directions(axes)
    pairs = {"T1": rcl.guo_table1_pair(directions), "N": rcl.nearest_axis_pair(directions)}
    print(f"B G source axis IDs ({len(axes)}; -1=Case V): {source_ids.tolist()}; "
          f"T1 pairs={pairs['T1'].tolist()}; nearest pairs={pairs['N'].tolist()}", flush=True)
    mp_map = rcl.compute_reach_map(axes, gammas)
    maps = {"constrained": rcl.compute_reach_map(axes, gammas, steering="constrained"),
            "null": rcl.compute_reach_map(axes, gammas, null_gain=GRADIENT_GAIN)}
    plans, metadata = {arm: [] for arm in G_ARMS}, {}
    for index, axis_id in enumerate(source_ids):
        reference_index = pair_gamma_index(mp_map, index, pairs["N"][index])
        center_reach = float(mp_map.center.r_reach[index, reference_index])
        cap = min(G_R_CAP, center_reach)
        choices = {arm: pair_gamma_index(maps[G_LAWS[arm]], index, pairs[G_RULES[arm]][index])
                   for arm in G_ARMS}
        if center_reach < G_R_CAP:
            print(f"B axis {axis_id}: reference cap clipped to center reach={cap:.6f} h0", flush=True)
        for angle in (QUICK_G_THETA_DEG if quick else G_THETA_DEG):
            reference = rcl.plan_reference(mp_map.center.radii, mp_map.center.rdot_max[index, reference_index],
                                           mp_map.inertia[index], np.deg2rad(angle), cap)
            metadata[(int(axis_id), float(np.rad2deg(reference.theta)))] = dict(
                reference_gamma_deg=GUO_GAMMAS_DEG[reference_index], reference_center_reach=center_reach,
                reference_cap_clipped=center_reach < G_R_CAP,
                **{f"ehat_{c}": directions[index, j] for j, c in enumerate("xyz")})
            for arm in G_ARMS:
                gamma_index = choices[arm]
                gamma = float(rcl.cmg.wrap(gammas[gamma_index]))
                plans[arm].append(rcl.Plan(int(axis_id), axes[index], reference.theta, arm, gamma,
                                           float(maps[G_LAWS[arm]].robust[index, gamma_index]), cap, cap,
                                           abs(gamma)/rcl.GIMBAL_RATE_MAX, reference, "G", 1.0/len(axes)))
    return plans, metadata


def same_gamma(left, right):
    """Return bool for equal wrapped gamma angles [rad], allowing representation roundoff."""
    return bool(abs(float(rcl.cmg.wrap(left-right))) <= GAMMA_EQUAL_ATOL)


def effective_margin(row):
    """Map a G row to min(sigma(A),sigma_c) for C or sigma(A) for null [h0/rad]."""
    return min(row["min_sigma"], row["min_sigma_c"]) if row["law"] == "constrained" else row["min_sigma"]


def run_g_family(plans, metadata, case_ids, inertias):
    """Run four G arm Plans x cases/J [kg m2]; return rows with rule/law/failure metadata.

    Arms sharing a law are batched together without changing any trajectory.
    same_gamma_as_other_rule compares T1/N within the same steering law.
    """
    rows = []
    for law in ("constrained", "null"):
        law_plans = [plan for arm in G_ARMS if G_LAWS[arm] == law for plan in plans[arm]]
        print(f"Running B {law}: rows={len(law_plans)*len(case_ids)}", flush=True)
        batch = rcl.simulate_batch(law_plans, case_ids, inertias, with_disturbance=True,
                                   null=dict(mode="gradient", gain=GRADIENT_GAIN) if law == "null" else None,
                                   steering="mp" if law == "null" else "constrained", measure_diagnostics=True)
        for row in batch.rows:
            arm = row["plan"]
            rule = G_RULES[arm]
            other = next(name for name in G_ARMS if G_LAWS[name] == law and G_RULES[name] != rule)
            other_plan = next(plan for plan in plans[other]
                              if (plan.axis_index, float(np.rad2deg(plan.theta))) == row_key(row)[:2])
            details = metadata[row_key(row)[:2]]
            direction = np.array([[details[f"ehat_{c}"] for c in "xyz"]])
            pair = rcl.guo_table1_pair(direction) if rule == "T1" else rcl.nearest_axis_pair(direction)
            row.update(arm=arm, rule=rule, law=law, pair=int(pair[0]),
                       steering="mp" if law == "null" else "constrained",
                       same_gamma_as_other_rule=same_gamma(np.deg2rad(row["gamma_deg"]), other_plan.gamma),
                       is_regression=False, kappa=1.0, inertia_group="scenario_G", **details)
            row.setdefault("min_sigma_c", None)
            row.setdefault("constraint_drift_max", None)
            row.setdefault("time_sigma_c_lt_0p2", None)
            row.setdefault("t_fold", None)
            row["effective_fail"] = bool(effective_margin(row) < rcl.SIGMA_FAIL)
            rows.append(row)
    return rows


def run_regressions():
    """Run the two fixed T007 Case V plans at 57.30 deg/case 2; return G-schema rows.

    The legacy MP gamma=0 reference/cap 1.875 h0 is deliberately retained.
    These rows are flagged and excluded from all four-arm G statistics.
    """
    legacy = t007.scenario_plans()
    plans = [legacy[arm] for arm in REGRESSION_ARMS]
    for plan, gamma_deg in zip(plans, REGRESSION_GAMMAS_DEG):
        if not same_gamma(plan.gamma, np.deg2rad(gamma_deg)):
            raise RuntimeError("T007 regression gamma does not match the prescribed fixed value.")
    print("Running fixed T007 regressions: gamma=0/60 deg, theta=57.30 deg, case=2", flush=True)
    batch = rcl.simulate_batch(plans, np.array([t007.SCENARIO_CASE]),
                               (rcl.J0+rcl.DELTA_J_GUO)[None], with_disturbance=True,
                               steering="constrained", measure_diagnostics=True)
    direction, _ = rcl.momentum_directions(t007.SCENARIO_AXIS)
    for row, rule, pair in zip(batch.rows, ("T1", "N"), (0, 2)):
        row.update(arm=row["plan"], rule=rule, law="constrained", pair=pair, steering="constrained",
                   same_gamma_as_other_rule=False, is_regression=True, kappa=1.0, inertia_group="scenario_G",
                   reference_gamma_deg=0.0, reference_cap_clipped=False,
                   **{f"ehat_{c}": direction[j] for j, c in enumerate("xyz")})
        row["effective_fail"] = bool(effective_margin(row) < rcl.SIGMA_FAIL)
        print(f"Regression {row['arm']}: t_fold={row['t_fold']} s; "
              f"min_sigma_c={row['min_sigma_c']:.9f} h0/rad; "
              f"max_torque_error={row['max_torque_error']:.9f} N m; "
              f"T_settle={row['T_settle']:.9f} s; settled={row['settled']}", flush=True)
    return batch.rows


def g_pairs(rows, left, right):
    """Return matched G row pairs [CSV units] for two arm labels, excluding regressions."""
    lookup = {row_key(row): row for row in rows if row["arm"] == right and not row["is_regression"]}
    return [(row, lookup[row_key(row)]) for row in rows if row["arm"] == left and not row["is_regression"]]


def print_g_summary(rows):
    """Print G failures/count differences, torque [N m], finite settling [s] from G rows."""
    print("B effective margin: constrained=min(sigma(A),sigma_c), null=sigma(A); "
          "failure<0.02, violation<0.2; fixed regressions excluded.")
    for arm in G_ARMS:
        subset = [row for row in rows if row["arm"] == arm and not row["is_regression"]]
        torque = finite_statistics([row["max_torque_error"] for row in subset])
        settle = finite_statistics([row["T_settle"] for row in subset])
        print(f"B {arm}: n={len(subset)}; effective_fail={sum(row['effective_fail'] for row in subset)}; "
              f"margin<0.2={sum(effective_margin(row) < rcl.SIGMA_STAR for row in subset)}; "
              f"unsettled={sum(not row['settled'] for row in subset)}; "
              f"max torque error median/max={torque[1]:.9f}/{torque[4]:.9f} N m; "
              f"T_settle median={settle[1]:.9f} s (finite={settle[0]}); "
              f"same gamma as other rule={sum(row['same_gamma_as_other_rule'] for row in subset)}", flush=True)
    for left, right in G_COMPARISONS:
        pairs = g_pairs(rows, left, right)
        difference = sum(int(a["effective_fail"])-int(b["effective_fail"]) for a, b in pairs)
        equal = sum(same_gamma(np.deg2rad(a["gamma_deg"]), np.deg2rad(b["gamma_deg"])) for a, b in pairs)
        print(f"B paired {left} - {right}: effective_fail count difference={difference}; "
              f"pairs={len(pairs)}; same/different gamma={equal}/{len(pairs)-equal}", flush=True)


def save_figure(a_rows, g_rows, path):
    """Write PNG at path: A settling differences [s], G counts/torque [N m], gamma-pair counts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    for label, cases in (("Design", rcl.DESIGN_CASES), ("Case 2", (2,)), ("Case 6", (6,))):
        values = np.array([row["Cg_minus_RgN2_settle_s"] for row in a_rows if row["inertia_case"] in cases])
        finite = values[np.isfinite(values)]
        if len(finite):
            panels[0].hist(finite, bins=HIST_BINS, histtype="step", linewidth=1.5,
                           label=f"{label} ({len(finite)}/{len(values)} finite)")
    panels[0].set(title="(a) Paired settling difference", xlabel="Cg - RgN2 [s]", ylabel="Rows")
    panels[0].legend(fontsize="small")
    x = np.arange(len(G_ARMS))
    failures, medians, maxima = [], [], []
    for arm in G_ARMS:
        subset = [row for row in g_rows if row["arm"] == arm and not row["is_regression"]]
        failures.append(sum(row["effective_fail"] for row in subset))
        torque = finite_statistics([row["max_torque_error"] for row in subset])
        medians.append(torque[1])
        maxima.append(torque[4])
    bars = panels[1].bar(x, failures, color="tab:blue", alpha=0.5, label="Effective failures")
    panels[1].bar_label(bars)
    panels[1].set(title="(b) G arm failures and torque error", xticks=x, xticklabels=G_ARMS,
                  ylabel="Effective failures", ylim=(0, max(1, max(failures)+1)))
    torque_axis = panels[1].twinx()
    torque_axis.plot(x, medians, "o-", color="tab:orange", label="Median max error")
    torque_axis.plot(x, maxima, "s--", color="tab:red", label="Largest max error")
    torque_axis.set(ylabel="Torque error [N m]")
    torque_axis.legend(loc="upper right", fontsize="small")
    pair_counts = {True: [], False: []}
    for left, right in G_COMPARISONS:
        pairs = g_pairs(g_rows, left, right)
        equal = sum(same_gamma(np.deg2rad(a["gamma_deg"]), np.deg2rad(b["gamma_deg"])) for a, b in pairs)
        pair_counts[True].append(equal)
        pair_counts[False].append(len(pairs)-equal)
    for equal, offset, label in ((True, -BAR_WIDTH/2.0, "Same gamma"), (False, BAR_WIDTH/2.0, "Different gamma")):
        bars = panels[2].bar(x+offset, pair_counts[equal], BAR_WIDTH, label=label)
        panels[2].bar_label(bars)
    panels[2].set(title="(c) Gamma in each paired comparison", ylabel="Matched row pairs", xticks=x,
                  xticklabels=[f"{left}\nvs {right}" for left, right in G_COMPARISONS])
    panels[2].legend(fontsize="small")
    for panel in panels:
        panel.grid(axis="y", alpha=0.25)
    fig.suptitle("T008: finite A settling pairs; G fixed regressions excluded")
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


def print_parameters(quick):
    """Print quick [bool], fixed experiment/control constants with units; return None."""
    print(f"T008 mode={'quick' if quick else 'full'}; date={OUTPUT_DATE}")
    print(f"A population={N_AXES}; map axes={2*QUICK_PER_STRATUM if quick else N_AXES}; "
          f"sample={2*QUICK_PER_STRATUM if quick else 2*rcl.TARGETS_PER_STRATUM}; "
          f"theta={QUICK_A_THETA_DEG if quick else rcl.THETA_DEG} deg; "
          f"cases={(1, 2) if quick else (1, 2, 3, 4, 5, 6)}; seed={rcl.RANDOM_SEED}")
    print(f"Guo gamma={GUO_GAMMAS_DEG} deg; psi={rcl.PSI_DEG} deg; rays=19; "
          f"sigma*={rcl.SIGMA_STAR} h0/rad; null gain={GRADIENT_GAIN} rad/s per D-gradient")
    print(f"B axes={QUICK_G_AXIS_COUNT if quick else G_AXIS_COUNT} including Case V; pool={G_POOL_SIZE}; "
          f"theta={QUICK_G_THETA_DEG if quick else G_THETA_DEG} deg; "
          f"cases={QUICK_G_CASE_IDS if quick else G_CASE_IDS}; arms={G_ARMS}; r_cap<={G_R_CAP} h0")
    print(f"kappa(A)={rcl.KAPPA}; kappa(B)=1; eta={rcl.ETA}; WN={rcl.WN} rad/s; XI={rcl.XI}; "
          f"SR lambda0={rcl.LAMBDA0}; mu={rcl.MU}; DT={rcl.DT} s; tail={rcl.SETTLING_TAIL} s")
    print(f"DR={rcl.DR} h0; R_MAX={rcl.R_MAX} h0; h0={rcl.H0} N m s; "
          f"torque limit={rcl.TAU_MAX} N m; gimbal limit={rcl.GIMBAL_RATE_MAX} rad/s")
    print(f"J0 [kg m2]=\n{rcl.J0}\nDelta J Guo [kg m2]=\n{rcl.DELTA_J_GUO}")
    print("Assumptions: finite 19-ray cone; gradient-null conversion at maximum MP radial speed; "
          "no gimbal acceleration limit; disturbances enabled; original open-loop reconfiguration.")
    print("G selection: northern rotation axes, rules on nominal -J0 e; sorted Fibonacci IDs, "
          "23 evenly spaced plus Case V. Four arms share nearest-pair best MP center reference; "
          "clipped only by center reach and 1.875 h0. Fixed 0/60 deg regressions keep T007 reference.")
    print("G approximates Case V using code J0/PD, not Guo's exact inertia/controller. "
          "T007 Cg/RgN rows and map maxima are read unchanged; no baseline rerun.", flush=True)


def main():
    """Parse --quick flag, run A/B, write three CSVs and one PNG; return None (CSV units above)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="8 A axes/cases 1,2 and 4 G axes/case 2")
    args = parser.parse_args()
    started = time.perf_counter()
    print_parameters(args.quick)
    null_map, selected, weights, angles = select_experiment(args.quick)
    map_rows = null_map_rows(null_map, selected if args.quick else np.arange(N_AXES))
    print_map_summary(map_rows)
    plans = rgn2_plans(null_map, selected, weights, angles, args.quick)
    case_ids, inertias, perturbation = experiment_inertias(args.quick)
    print(f"Case 6 ||Delta J||_F/||J0||_F={np.linalg.norm(perturbation)/np.linalg.norm(rcl.J0):.12f}", flush=True)
    a_rows = run_rgn2(plans, case_ids, inertias).rows
    print_a_summary(a_rows)
    g_plans, metadata = g_family_plans(args.quick)
    g_cases = np.array(QUICK_G_CASE_IDS if args.quick else G_CASE_IDS)
    g_inertias = np.array([rcl.J0 if case == 1 else rcl.J0+rcl.DELTA_J_GUO for case in g_cases])
    g_rows = run_g_family(g_plans, metadata, g_cases, g_inertias)
    g_rows.extend(run_regressions())
    print_g_summary(g_rows)
    suffix = "_quick" if args.quick else ""
    for name, rows in (("null_map", map_rows), ("rgn2_closed_loop", a_rows), ("g_family", g_rows)):
        path = ROOT / "results/data" / f"{OUTPUT_DATE}_t008_{name}{suffix}.csv"
        t007.write_csv(path, rows)
        print(f"Wrote {path.relative_to(ROOT)} ({len(rows)} rows)")
    figure = ROOT / "results/figures" / f"{OUTPUT_DATE}_t008{suffix}.png"
    save_figure(a_rows, g_rows, figure)
    print(f"Wrote {figure.relative_to(ROOT)}")
    print(f"Elapsed: {time.perf_counter()-started:.3f} s", flush=True)


if __name__ == "__main__":
    main()
