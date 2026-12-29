"""T012: add the torque-free straight-line return candidate N-TR to successive slews at beta*.

Units: rad, s, h0=50 N m s, sigma [h0/rad], torque [N m].
Assumptions: the straight-line structure was checked only at beta*. The actual state is not projected on the
line or family, and the open-loop reconfiguration passes a rank-2 point. The constrained law passes the same
point between adjacent candidates. The zero_mean disturbance, reset of the attitude reference only, continued
omega/delta/disturbance time, and no gimbal acceleration limit are as in T011.
The total sequence time is sum(T_settle). T_settle already includes the reconfiguration.
--quick is the same prefix sample as T011; the full run needs an explicit CLI call.
"""

import argparse
from dataclasses import dataclass
import json
import time

import numpy as np

import robust_closed_loop as rcl
import t010_single_maneuver_check as t010
import t011_sequence_check as t011
from constrained_closed_loop_check import write_csv
from null_feedback_check import experiment_inertias

ROOT = t011.ROOT
OUTPUT_DATE = "20261130"
POLICIES = ("C-NT", "C-T6", "N-T", "N-TR")
COMPARISONS = (("C-NT", "N-TR"), ("C-NT", "N-T"), ("N-TR", "N-T"))
CASE_IDS = t011.CASE_IDS
LINE_TOL = 0.1  # rad
H0_LINES = (("L1", np.deg2rad(-30.0), np.array([1.0, 1.0, -1.0, -1.0])),
            ("L2", np.deg2rad(30.0), np.array([1.0, -1.0, -1.0, 1.0])),
            ("L3", np.deg2rad(90.0), np.ones(4)))


def h0_line_projection(delta):
    """Return the exact torus-nearest (name, zeta0, s, distance) [rad] of the three lines.

    Since v_i=+/-1, this minimizes the squared distance of the four circular coordinates of
    (delta-zeta0*e)*v. The mean for every cut position of family_projection is reused.
    The global minimum is found without a grid search; ties are resolved in the order L1/L2/L3.
    """
    projections = []
    for name, zeta0, v in H0_LINES:
        transformed = (np.asarray(delta)-rcl.family(zeta0))*v*rcl.CONSTRAINT_E
        s, distance = t011.family_projection(transformed)
        projections.append((name, float(zeta0), s, distance))
    return min(projections, key=lambda item: item[3])


def signed_segment(direction, displacement):
    """Convert a signed shift [rad] to zero or one segment with rate components of +/-1 rad/s."""
    return [(np.sign(displacement)*direction, float(abs(displacement)))] if displacement != 0.0 else []


def return_segments(delta, gamma, projection=None):
    """Return two segments from the nearest line through its closer intersection (s=0 or pi).

    The actual delta is not overwritten by the projected point. The projection residual is therefore
    kept during the linear motion, and the H error of a state near the line is measured in the actual RK4.
    If both intersections are equally far, s=0 is used. gamma [rad] is the target family candidate.
    """
    name, zeta0, s, _ = h0_line_projection(delta) if projection is None else projection
    v = next(v for line, _, v in H0_LINES if line == name)
    meetings = np.array([0.0, np.pi])
    travel = rcl.cmg.wrap(meetings-s)
    nearest = int(np.argmin(np.abs(travel)))
    zeta_meet = rcl.cmg.wrap(zeta0+meetings[nearest])
    return (signed_segment(v, float(travel[nearest]))
            + signed_segment(rcl.CONSTRAINT_E, float(rcl.cmg.wrap(gamma-zeta_meet))))


@dataclass
class Selection:
    """Hold the slew plan, the segments to run, and the choice (stay/gamma/return_gamma)."""

    plan: rcl.Plan
    segments: list
    option: str


def choose_plan(maneuver, policy, delta, reach_map, axis_index, stay_profile=None):
    """Keep the T011 choices and add six family candidates after a straight-line return for N-TR only."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")
    projection = h0_line_projection(delta)
    family_distance = t011.family_projection(delta)[1]
    if (policy != "N-TR" or family_distance <= t011.FAMILY_TOL
            or projection[3] > LINE_TOL):
        plan, displacement, stay = t011.choose_plan(maneuver,
            "N-T" if policy == "N-TR" else policy, delta, reach_map, axis_index, stay_profile)
        return Selection(plan, signed_segment(rcl.CONSTRAINT_E, displacement), "stay" if stay else "gamma")
    stay_rates, stay_reach = stay_profile
    rates = np.concatenate((stay_rates[None], reach_map.center.rdot_max[axis_index]))
    reach = np.r_[stay_reach, reach_map.robust[axis_index]]
    gammas = np.r_[rcl.cmg.wrap(delta @ rcl.CONSTRAINT_E/4.0), rcl.cmg.wrap(t011.GAMMAS)]
    paths = [[]]+[return_segments(delta, gamma, projection) for gamma in gammas[1:]]
    travel = np.array([sum(duration for _, duration in path) for path in paths])
    radii, inertia = reach_map.center.radii, reach_map.inertia[axis_index]
    theta = np.deg2rad(abs(maneuver.theta_deg))
    times, _ = rcl.minimum_time(radii, rcl.ETA*rates, inertia, theta, rcl.KAPPA*reach)
    best = int(np.lexsort((travel, times+travel))[0])
    if not np.isfinite(times[best]):
        raise ValueError(f"No feasible plan: N-TR, axis={maneuver.axis_index}, theta={maneuver.theta_deg}")
    reference = rcl.plan_reference(radii, rates[best], inertia, theta, rcl.KAPPA*reach[best])
    plan = rcl.Plan(maneuver.axis_index, maneuver.signed_axis, float(theta), "R", float(gammas[best]),
                    float(reach[best]), float(reach[best]), float(rcl.KAPPA*reach[best]),
                    float(travel[best]), reference, maneuver.stratum, 1.0)
    return Selection(plan, paths[best], "stay" if best == 0 else "return_gamma")


def run_sequences(sequences, policies=POLICIES, case_ids=CASE_IDS,
                  disturbance_mode="zero_mean", verbose=True):
    """Run the four policies with the same inputs and state continuation as T011; return slew rows and run times [s]."""
    ids, inertias, _ = experiment_inertias()
    matrices = {int(case): matrix for case, matrix in zip(ids, inertias)}
    states, clocks, rows = {}, {}, []
    for sequence in sequences:
        for policy in policies:
            for case in case_ids:
                key = (sequence.sequence_id, policy, case)
                states[key], clocks[key] = np.r_[1.0, np.zeros(10)], 0.0
    timings = dict(maps=0.0, online_planning=0.0, simulation=0.0)
    with t010.beta_context(t010.BETA_STAR_RAD):
        started = time.perf_counter()
        maps, lookup = t011.build_maps(sequences,
            tuple("N-T" if p == "N-TR" else p for p in policies), verbose)
        timings["maps"] = time.perf_counter()-started
        for k in range(max(len(sequence.maneuvers) for sequence in sequences)):
            for law in ("constrained", "mp"):
                group = [p for p in policies if p.startswith("C-") == (law == "constrained")]
                if not group:
                    continue
                for case in case_ids:
                    work = [(sequence, policy) for sequence in sequences
                            if k < len(sequence.maneuvers) for policy in group]
                    keys = [(sequence.sequence_id, policy, case) for sequence, policy in work]
                    initial = np.stack([states[key] for key in keys])
                    initial[:, :4] = np.array([1.0, 0.0, 0.0, 0.0])
                    offsets = np.array([clocks[key] for key in keys])
                    maneuvers = [sequence.maneuvers[k] for sequence, _ in work]
                    if verbose:
                        print(f"Step {k+1}: law={law}, case={case}, rows={len(work)}", flush=True)
                    started = time.perf_counter()
                    if law == "mp":
                        directions, _ = rcl.momentum_directions(np.array([m.signed_axis for m in maneuvers]))
                        center = rcl.trace_paths(initial[:, 7:], directions, store_rates=True,
                                                 null_gain=t011.GRADIENT_GAIN)
                        reach = rcl.robust_reach(initial[:, 7:], directions, null_gain=t011.GRADIENT_GAIN)
                    selections = [choose_plan(m, policy, initial[i, 7:], maps[law],
                        lookup[m.signed_axis.tobytes()],
                        (center.rdot_max[i], reach[i]) if law == "mp" else None)
                        for i, (m, (_, policy)) in enumerate(zip(maneuvers, work))]
                    timings["online_planning"] += time.perf_counter()-started
                    started = time.perf_counter()
                    batch = rcl.simulate_batch([s.plan for s in selections], [case], matrices[case][None],
                        steering=law, null=dict(mode="gradient", gain=t011.GRADIENT_GAIN) if law == "mp" else None,
                        measure_diagnostics=True, box_diagnostics=law == "constrained",
                        initial_states=initial, reconfiguration_segments=[s.segments for s in selections],
                        time_offsets=offsets, disturbance_mode=disturbance_mode)
                    timings["simulation"] += time.perf_counter()-started
                    for i, (row, final) in enumerate(zip(batch.rows, batch.final_state)):
                        sequence, policy = work[i]
                        selection = selections[i]
                        plan, segments = selection.plan, selection.segments
                        displacement = sum((v*duration for v, duration in segments), np.zeros(4))
                        start_delta = initial[i, 7:]+displacement
                        constrained = law == "constrained"
                        margin = row["min_sigma_c"] if constrained else row["min_sigma"]
                        line, zeta0, s, distance = h0_line_projection(initial[i, 7:])
                        a_end = rcl.cmg.jacobian(final[7:])
                        row.update(scenario=sequence.scenario, sequence_id=sequence.sequence_id,
                            maneuver_index=k+1, policy=policy, requested_theta_deg=maneuvers[i].theta_deg,
                            requested_axis_x=float(maneuvers[i].axis[0]),
                            requested_axis_y=float(maneuvers[i].axis[1]),
                            requested_axis_z=float(maneuvers[i].axis[2]),
                            selected_option=selection.option,
                            selected_gamma="stay" if selection.option == "stay" else float(np.rad2deg(plan.gamma)),
                            reconfiguration_segments=json.dumps([(v.tolist(), t) for v, t in segments]),
                            disturbance_mode=disturbance_mode, beta_deg=t010.BETA_STAR_DEG,
                            family_threshold_rad=t011.FAMILY_TOL, line_threshold_rad=LINE_TOL,
                            psi_deg=rcl.PSI_DEG, sigma_star=rcl.SIGMA_STAR,
                            null_gain=t011.GRADIENT_GAIN if law == "mp" else 0.0,
                            sequence_time_start=float(offsets[i]),
                            sequence_time_end=float(offsets[i]+row["end_time"]),
                            sequence_settle_time=float(offsets[i]+row["T_settle"]),
                            maneuver_settle_time=row["T_settle"]-row["reconfiguration_time"],
                            total_time_component=row["T_settle"],
                            start_line=line, start_line_zeta0=zeta0, start_line_s=s,
                            start_line_distance=distance,
                            start_family_distance=t011.family_projection(initial[i, 7:])[1],
                            start_H_norm=float(np.linalg.norm(rcl.cmg.H(start_delta))),
                            before_reconfiguration_H_norm=float(np.linalg.norm(rcl.cmg.H(initial[i, 7:]))),
                            start_total_momentum_norm=t011.total_momentum_norm(initial[i], matrices[case]),
                            end_total_momentum_norm=t011.total_momentum_norm(final, matrices[case]),
                            end_family_distance=t011.family_projection(final[7:])[1],
                            end_det=float(np.linalg.det(a_end @ a_end.T)),
                            effective_fail=bool(margin < rcl.SIGMA_FAIL),
                            success=bool(margin >= rcl.SIGMA_FAIL and row["settled"]),
                            margin_violation=bool(margin < rcl.SIGMA_STAR),
                            box_exit=bool(constrained and row["max_member_coordinate"] >= rcl.PARAMETER_BOX_LIMIT),
                            initial_state=json.dumps(initial[i].tolist()), final_state=json.dumps(final.tolist()))
                        if not constrained:
                            row.update(min_sigma_c=None, constraint_drift_max=None, t_fold=None,
                                       time_sigma_c_lt_0p2=None, max_member_coordinate=None)
                        rows.append(row)
                        states[keys[i]], clocks[keys[i]] = final.copy(), row["sequence_time_end"]
    return rows, timings


def summarize(rows):
    """Return sequence rows of sum(T_settle) and rows of signed paired-difference statistics per scenario."""
    grouped = {}
    for row in rows:
        key = row["scenario"], row["sequence_id"], row["inertia_case"], row["policy"]
        grouped.setdefault(key, []).append(row)
    summary = []
    for (scenario, sequence_id, case, policy), group in grouped.items():
        summary.append(dict(row_type="sequence", scenario=scenario, sequence_id=sequence_id,
            inertia_case=case, policy=policy, maneuvers=len(group),
            total_time=float(np.sum([r["T_settle"] for r in group])),
            elapsed_time=float(np.sum([r["end_time"] for r in group])),
            total_reconfiguration_time=sum(r["reconfiguration_time"] for r in group),
            reconfiguration_count=sum(r["reconfiguration_time"] > 0.0 for r in group),
            failures=sum(r["effective_fail"] for r in group),
            margin_violations=sum(r["margin_violation"] for r in group),
            box_exits=sum(r["box_exit"] for r in group), unsettled=sum(not r["settled"] for r in group)))
    for scenario in sorted({r["scenario"] for r in rows}):
        for left, right in COMPARISONS:
            lookup = {p: {(r["sequence_id"], r["inertia_case"]): r["total_time"] for r in summary
                if r["row_type"] == "sequence" and r["scenario"] == scenario and r["policy"] == p}
                for p in (left, right)}
            if not lookup[left] or not lookup[right]:
                continue
            if lookup[left].keys() != lookup[right].keys():
                raise ValueError(f"Unpaired sequence rows: {scenario}, {left}, {right}")
            values = np.array([value-lookup[right][key] for key, value in lookup[left].items()])
            finite = values[np.isfinite(values)]
            summary.append(dict(row_type="paired", scenario=scenario, left=left, right=right,
                pairs=len(values), finite_pairs=len(finite), negative_pairs=int(np.sum(finite < 0.0)),
                median_difference=float(np.median(finite)) if len(finite) else np.nan,
                mean_difference=float(np.mean(finite)) if len(finite) else np.nan,
                maximum_difference=float(np.max(finite)) if len(finite) else np.nan))
    return summary


def print_summary(rows, summary):
    """Print totals/failures/violations per policy and paired differences. The number of excluded NaN is stated."""
    print("Time definitions: total_time=sum(T_settle), reconfiguration counted once; "
          "elapsed_time=sum(reconfiguration+plan+30 s tail).")
    for scenario in ("S1", "S2"):
        for policy in POLICIES:
            group = [r for r in summary if r["row_type"] == "sequence"
                     and r["scenario"] == scenario and r["policy"] == policy]
            finite = np.array([r["total_time"] for r in group if np.isfinite(r["total_time"])])
            print(f"{scenario} {policy}: sequences={len(group)}, finite={len(finite)}, "
                  f"sum(T_settle) median={np.median(finite) if len(finite) else np.nan:.9f} s; "
                  f"failures={sum(r['failures'] for r in group)}, "
                  f"violations={sum(r['margin_violations'] for r in group)}, "
                  f"box_exits={sum(r['box_exits'] for r in group)}, "
                  f"unsettled={sum(r['unsettled'] for r in group)}")
        for pair in (r for r in summary if r["row_type"] == "paired" and r["scenario"] == scenario):
            print(f"{scenario} {pair['left']}-{pair['right']}: finite pairs={pair['finite_pairs']}/{pair['pairs']}; "
                  f"median={pair['median_difference']:.9f}, mean={pair['mean_difference']:.9f}, "
                  f"max={pair['maximum_difference']:.9f} s; negative pairs={pair['negative_pairs']}")
    returns = [r for r in rows if r["selected_option"] == "return_gamma"]
    print(f"Rows={len(rows)}; sequence summaries={sum(r['row_type'] == 'sequence' for r in summary)}; "
          f"return selections={len(returns)}; "
          f"return max_reconfiguration_H={max((r['max_reconfiguration_H'] for r in returns), default=np.nan):.12e} h0",
          flush=True)


def save_figure(rows, summary, path):
    """Save the empirical CDFs of sum(T_settle) per scenario and of the reconfiguration time per slew."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for column, scenario in enumerate(("S1", "S2")):
        for index, (source, field, label) in enumerate((
            ([r for r in summary if r["row_type"] == "sequence"], "total_time", "Sum(T_settle) [s]"),
            (rows, "reconfiguration_time", "Reconfiguration per maneuver [s]"))):
            panel = panels[index, column]
            for policy in POLICIES:
                all_values = np.array([r[field] for r in source
                                       if r["scenario"] == scenario and r["policy"] == policy])
                values = np.sort(all_values[np.isfinite(all_values)])
                if len(values):
                    panel.step(values, np.arange(1, len(values)+1)/len(values), where="post", marker="o",
                               label=f"{policy} ({len(values)}/{len(all_values)})")
            panel.set(title=scenario, xlabel=label, ylabel="Empirical CDF", ylim=(0.0, 1.05))
            panel.grid(alpha=0.25)
            panel.legend()
    fig.suptitle("T012 beta*: zero-mean disturbance, inertia cases 1/3\n"
                 "T_settle includes reconfiguration once; finite sequences shown")
    fig.savefig(path, dpi=t011.FIGURE_DPI)
    plt.close(fig)


def main():
    """Print the parameters before and the summary after the run; write the two given CSV files and one PNG."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="S1 1x3, S2 2x2, cases 1/3; 56 rows.")
    args = parser.parse_args()
    started = time.perf_counter()
    sequences = t011.make_scenarios(args.quick)
    print(f"T012 quick={args.quick}; beta={t010.BETA_STAR_DEG:.10f} deg; policies={POLICIES}; "
          f"cases={CASE_IDS}; disturbance=zero_mean; seed={t011.RANDOM_SEED}", flush=True)
    for scenario in ("S1", "S2"):
        group = [s for s in sequences if s.scenario == scenario]
        print(f"{scenario}: sequences={len(group)}; lengths={[len(s.maneuvers) for s in group]}", flush=True)
    print(f"gamma={t010.GUO_GAMMAS_DEG} deg; psi={rcl.PSI_DEG} deg; rays=19; "
          f"sigma*={rcl.SIGMA_STAR} h0/rad; fail={rcl.SIGMA_FAIL} h0/rad; "
          f"kappa={rcl.KAPPA}; eta={rcl.ETA}; gradient_gain={t011.GRADIENT_GAIN}; "
          f"DT={rcl.DT} s; tail={rcl.SETTLING_TAIL} s; "
          f"family threshold={t011.FAMILY_TOL} rad; line threshold={LINE_TOL} rad", flush=True)
    print(f"h0={rcl.H0} N m s; gimbal rate={rcl.GIMBAL_RATE_MAX} rad/s; "
          f"WN={rcl.WN}; XI={rcl.XI}; SR lambda0={rcl.LAMBDA0}; mu={rcl.MU}", flush=True)
    print("Limitations: open-loop reconfiguration with controller off passes rank-2 points "
          "(also crossed between adjacent constrained candidates); line structure verified only at beta*; "
          "body-fixed zero-mean forcing; no gimbal acceleration limit. "
          "Only attitude reference resets; omega/delta/absolute time continue; no state projection. "
          "Failure/margin diagnostics exclude reconfiguration; max_reconfiguration_H covers its RK stages/endpoints.",
          flush=True)
    rows, timings = run_sequences(sequences)
    summary = summarize(rows)
    print_summary(rows, summary)
    suffix = "_quick" if args.quick else ""
    paths = (ROOT / f"results/data/{OUTPUT_DATE}_t012_sequences{suffix}.csv",
             ROOT / f"results/data/{OUTPUT_DATE}_t012_summary{suffix}.csv",
             ROOT / f"results/figures/{OUTPUT_DATE}_t012{suffix}.png")
    write_csv(paths[0], rows)
    write_csv(paths[1], summary)
    save_figure(rows, summary, paths[2])
    elapsed = time.perf_counter()-started
    print(f"Outputs: {[str(path.relative_to(ROOT)) for path in paths]}")
    print(f"Elapsed: total={elapsed:.3f} s; maps={timings['maps']:.3f} s; "
          f"online planning={timings['online_planning']:.3f} s; simulation={timings['simulation']:.3f} s")
    if args.quick:
        full = t011.make_scenarios()
        axis_factor = len(t011.unique_axes(full))/len(t011.unique_axes(sequences))
        row_factor = sum(len(s.maneuvers) for s in full)/sum(len(s.maneuvers) for s in sequences)
        estimate = timings["maps"]*axis_factor+(timings["online_planning"]+timings["simulation"])*row_factor
        print(f"Full runtime estimate: maps x{axis_factor:.6f}, remaining work x{row_factor:.6f}: "
              f"{estimate:.3f} s ({estimate/60.0:.3f} min). Approximate: batching, horizons, "
              "and later baseline states can change runtime. Full mode was not run.", flush=True)


if __name__ == "__main__":
    main()
