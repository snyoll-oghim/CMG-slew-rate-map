"""T011: paired comparison of the time and margin of successive slews at beta*, including reconfiguration.

Units: rad, s, h0=50 N m s, sigma [h0/rad], torque [N m].
Assumptions: the disturbance is zero_mean and fixed in the body frame. Only q is reset to identity just before
the reconfiguration of each slew. omega, delta, and absolute time continue from the end of the 30 s tail.
The baseline returns to the family above a threshold of 0.05 rad; the residual state is not projected on the family.
The finite 19-ray cone is no guarantee along the trajectory, and there is no gimbal acceleration limit.

total_time=sum(reconfiguration_time+T_settle) is stored as specified.
T_settle of T010 already includes the reconfiguration, so total_settling_time=sum(T_settle)
is stored as well. The clock until the next slew is elapsed_time (plan + reconfiguration + tail).
--quick: three slews of the first S1 sequence, two slews of the first axis of each S2 stratum, inertia cases 1/3.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np

import robust_closed_loop as rcl
import t010_single_maneuver_check as t010
from constrained_closed_loop_check import write_csv
from null_feedback_check import experiment_inertias

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DATE = "20261130"
POLICIES = ("C-NT", "C-T6", "N-T")
COMPARISONS = (("C-NT", "N-T"), ("C-T6", "N-T"), ("C-NT", "C-T6"))
CASE_IDS = (1, 3)
RANDOM_SEED = 20261201
S1_COUNT, S1_LENGTH = 8, 12
S2_PER_STRATUM, S2_LENGTH = 4, 6
QUICK_S1_COUNT, QUICK_S1_LENGTH = 1, 3
QUICK_S2_PER_STRATUM, QUICK_S2_LENGTH = 1, 2
S1_ANGLE_RANGE_DEG = (60.0, 180.0)
SHUTTLE_ANGLE_DEG = 90.0
FAMILY_TOL = 0.05  # rad
GAMMAS = np.deg2rad(t010.GUO_GAMMAS_DEG)
GRADIENT_GAIN = t010.GRADIENT_GAIN
FIGURE_DPI = 160


@dataclass
class Maneuver:
    """Hold the input eigenaxis [1], signed angle [deg], source axis ID, and stratum."""

    axis: np.ndarray
    theta_deg: float
    axis_index: int
    stratum: str

    @property
    def signed_axis(self):
        """Return the unit axis with a negative slew angle written as a reversed axis."""
        return np.sign(self.theta_deg)*self.axis


@dataclass
class Sequence:
    """Slew list that pairs the policies and inertia cases with the same input."""

    scenario: str
    sequence_id: str
    maneuvers: tuple


def make_scenarios(quick=False):
    """Make S1 with a fixed seed and S2 from the first four T010 axes of each stratum. quick is a prefix of it."""
    rng = np.random.default_rng(RANDOM_SEED)
    axes = rng.standard_normal((S1_COUNT, S1_LENGTH, 3))
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    angles = rng.uniform(*S1_ANGLE_RANGE_DEG, size=(S1_COUNT, S1_LENGTH))
    count = QUICK_S1_COUNT if quick else S1_COUNT
    length = QUICK_S1_LENGTH if quick else S1_LENGTH
    sequences = [Sequence("S1", f"S1-{index:02d}", tuple(
        Maneuver(axes[index, k], float(angles[index, k]), index*S1_LENGTH+k, "random")
        for k in range(length))) for index in range(count)]
    axes, selected, _, strata, _ = t010.select_experiment()
    per_stratum = QUICK_S2_PER_STRATUM if quick else S2_PER_STRATUM
    length = QUICK_S2_LENGTH if quick else S2_LENGTH
    for label in ("b", "o"):
        for index in np.flatnonzero(strata == label)[:per_stratum]:
            sequences.append(Sequence("S2", f"S2-{selected[index]:03d}", tuple(
                Maneuver(axes[index], SHUTTLE_ANGLE_DEG*(-1)**k, int(selected[index]), label)
                for k in range(length))))
    return sequences


def family_projection(delta):
    """Exact (zeta, distance) [rad] of the torus distance min_zeta ||wrap(delta-zeta*e)||.

    All cut positions of the four circular coordinates are enumerated. The result does not depend on a grid step,
    and integer 2*pi shifts or families that cross +/-pi give the same distance.
    """
    ordered = np.sort(rcl.cmg.wrap(np.asarray(delta)*rcl.CONSTRAINT_E))
    lifts = ordered[None, :]+2.0*np.pi*(np.arange(4)[None, :] < np.arange(4)[:, None])
    zetas = rcl.cmg.wrap(np.mean(lifts, axis=-1))
    distances = np.linalg.norm(rcl.cmg.wrap(delta-rcl.family(zetas)), axis=-1)
    best = int(np.argmin(distances))
    return float(zetas[best]), float(distances[best])


def candidate_indices(policy, direction, delta):
    """Return the candidate indices on the family of a policy and the shift along e [rad]. N-T stay is separate."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")
    if policy == "N-T" and family_projection(delta)[1] > FAMILY_TOL:
        return np.array([], dtype=int), np.array([], dtype=float)
    indices = np.arange(len(GAMMAS))
    if policy == "C-NT":
        pair = np.deg2rad(rcl.MODE_PAIR_GAMMAS_DEG[int(rcl.nearest_axis_pair(direction))])
        indices = indices[np.any(np.abs(rcl.cmg.wrap(GAMMAS[:, None]-pair))
                                 <= rcl.MEMBER_GAMMA_ATOL, axis=-1)]
    # The nearest family coordinate on the torus sets only the shift; the residual delta is not removed.
    zeta = family_projection(delta)[0]
    travel = rcl.cmg.wrap(GAMMAS[indices]-zeta)
    travel[np.abs(travel) <= rcl.MEMBER_GAMMA_ATOL] = 0.0
    return indices, travel


def unique_axes(sequences):
    """Remove duplicate axes, slew sign included, in order of first appearance."""
    return np.array(list({m.signed_axis.tobytes(): m.signed_axis
                         for sequence in sequences for m in sequence.maneuvers}.values()))


def build_maps(sequences, policies, verbose=True):
    """Precompute the plans on the family at beta* with the same center-rate/box-cone maps as T010."""
    axes = unique_axes(sequences)
    lookup = {axis.tobytes(): index for index, axis in enumerate(axes)}
    maps = {}
    laws = ([("constrained", 0.0)] if any(p.startswith("C-") for p in policies) else [])
    if "N-T" in policies:
        laws.append(("mp", GRADIENT_GAIN))
    for law, gain in laws:
        if verbose:
            print(f"Map: law={law}, signed axes={len(axes)}, members={len(GAMMAS)}, "
                  f"parameter_box={law == 'constrained'}", flush=True)
        maps[law] = rcl.compute_reach_map(axes, GAMMAS, steering=law, null_gain=gain,
                                         parameter_box=law == "constrained")
    return maps, lookup


def choose_plan(maneuver, policy, delta, reach_map, axis_index, stay_profile=None):
    """Return (Plan, shift [rad], stay flag) with the least reconfiguration+plan time from the current state."""
    direction = reach_map.directions[axis_index]
    members, displacements = candidate_indices(policy, direction, delta)
    rates = reach_map.center.rdot_max[axis_index, members]
    radii = reach_map.center.radii
    reach = reach_map.robust[axis_index, members]
    gammas = rcl.cmg.wrap(GAMMAS[members])
    if policy == "N-T":
        stay_rates, stay_reach = stay_profile
        rates = np.concatenate((stay_rates[None], rates))
        reach = np.r_[stay_reach, reach]
        gammas = np.r_[rcl.cmg.wrap(delta @ rcl.CONSTRAINT_E/4.0), gammas]
        displacements = np.r_[0.0, displacements]
    theta = np.deg2rad(abs(maneuver.theta_deg))
    inertia = reach_map.inertia[axis_index]
    times, _ = rcl.minimum_time(radii, rcl.ETA*rates, inertia, theta, rcl.KAPPA*reach)
    travel = np.abs(displacements)/rcl.GIMBAL_RATE_MAX
    best = int(np.lexsort((travel, times+travel))[0])
    if not np.isfinite(times[best]):
        raise ValueError(f"No feasible plan: {policy}, axis={maneuver.axis_index}, "
                         f"theta={maneuver.theta_deg}, family distance={family_projection(delta)[1]}")
    reference = rcl.plan_reference(radii, rates[best], inertia, theta, rcl.KAPPA*reach[best])
    plan = rcl.Plan(maneuver.axis_index, maneuver.signed_axis, float(theta), "R", float(gammas[best]),
                    float(reach[best]), float(reach[best]), float(rcl.KAPPA*reach[best]),
                    float(travel[best]), reference, maneuver.stratum, 1.0)
    return plan, float(displacements[best]), policy == "N-T" and best == 0


def total_momentum_norm(state, inertia):
    """Magnitude of the total inertial angular momentum [h0]; from body components, since it is rotation invariant."""
    return float(np.linalg.norm(inertia @ state[4:7]/rcl.H0+rcl.cmg.H(state[7:])))


def run_sequences(sequences, policies=POLICIES, case_ids=CASE_IDS,
                  disturbance_mode="zero_mean", verbose=True):
    """Continue omega/delta and absolute time from the end of the settling tail; return slew rows and run times [s]."""
    ids, inertias, _ = experiment_inertias()
    matrices = {int(case): matrix for case, matrix in zip(ids, inertias)}
    states, clocks, rows = {}, {}, []
    for sequence in sequences:
        for policy in policies:
            for case in case_ids:
                key = (sequence.sequence_id, policy, case)
                states[key] = np.r_[1.0, np.zeros(10)]
                clocks[key] = 0.0
    timings = dict(maps=0.0, online_planning=0.0, simulation=0.0)
    with t010.beta_context(t010.BETA_STAR_RAD):
        started = time.perf_counter()
        maps, lookup = build_maps(sequences, policies, verbose)
        timings["maps"] = time.perf_counter()-started
        for k in range(max(len(sequence.maneuvers) for sequence in sequences)):
            for law in ("constrained", "mp"):
                group = [p for p in policies if (p != "N-T") == (law == "constrained")]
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
                                                 null_gain=GRADIENT_GAIN)
                        reach = rcl.robust_reach(initial[:, 7:], directions, null_gain=GRADIENT_GAIN)
                    selections = [choose_plan(m, policy, initial[i, 7:], maps[law],
                        lookup[m.signed_axis.tobytes()],
                        (center.rdot_max[i], reach[i]) if law == "mp" else None)
                        for i, (m, (_, policy)) in enumerate(zip(maneuvers, work))]
                    timings["online_planning"] += time.perf_counter()-started
                    started = time.perf_counter()
                    batch = rcl.simulate_batch([item[0] for item in selections], [case], matrices[case][None],
                        steering=law, null=dict(mode="gradient", gain=GRADIENT_GAIN) if law == "mp" else None,
                        measure_diagnostics=True, box_diagnostics=law == "constrained",
                        initial_states=initial, reconfiguration_deltas=np.array([s[1] for s in selections]),
                        time_offsets=offsets, disturbance_mode=disturbance_mode)
                    timings["simulation"] += time.perf_counter()-started
                    for i, (row, final) in enumerate(zip(batch.rows, batch.final_state)):
                        sequence, policy = work[i]
                        plan, displacement, stay = selections[i]
                        start_delta = initial[i, 7:]+rcl.family(displacement)
                        constrained = law == "constrained"
                        margin = row["min_sigma_c"] if constrained else row["min_sigma"]
                        a_end = rcl.cmg.jacobian(final[7:])
                        row.update(scenario=sequence.scenario, sequence_id=sequence.sequence_id,
                            maneuver_index=k+1, policy=policy, requested_theta_deg=maneuvers[i].theta_deg,
                            requested_axis_x=float(maneuvers[i].axis[0]),
                            requested_axis_y=float(maneuvers[i].axis[1]),
                            requested_axis_z=float(maneuvers[i].axis[2]),
                            selected_gamma="stay" if stay else float(np.rad2deg(plan.gamma)),
                            reconfiguration_delta=displacement, disturbance_mode=disturbance_mode,
                            beta_deg=t010.BETA_STAR_DEG, family_threshold_rad=FAMILY_TOL,
                            psi_deg=rcl.PSI_DEG, sigma_star=rcl.SIGMA_STAR,
                            null_gain=GRADIENT_GAIN if law == "mp" else 0.0,
                            sequence_time_start=float(offsets[i]),
                            sequence_time_end=float(offsets[i]+row["end_time"]),
                            sequence_settle_time=float(offsets[i]+row["T_settle"]),
                            maneuver_settle_time=row["T_settle"]-row["reconfiguration_time"],
                            total_time_component=row["reconfiguration_time"]+row["T_settle"],
                            start_family_distance=family_projection(initial[i, 7:])[1],
                            start_H_norm=float(np.linalg.norm(rcl.cmg.H(start_delta))),
                            before_reconfiguration_H_norm=float(np.linalg.norm(rcl.cmg.H(initial[i, 7:]))),
                            start_total_momentum_norm=total_momentum_norm(initial[i], matrices[case]),
                            end_total_momentum_norm=total_momentum_norm(final, matrices[case]),
                            end_family_distance=family_projection(final[7:])[1],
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
                        states[keys[i]] = final.copy()
                        clocks[keys[i]] = row["sequence_time_end"]
    return rows, timings


def summarize(rows):
    """Return totals per sequence and paired differences [s]. Unsettled NaN values are not hidden in finite totals."""
    grouped = {}
    for row in rows:
        key = row["scenario"], row["sequence_id"], row["inertia_case"], row["policy"]
        grouped.setdefault(key, []).append(row)
    summary = []
    for (scenario, sequence_id, case, policy), group in grouped.items():
        summary.append(dict(scenario=scenario, sequence_id=sequence_id, inertia_case=case, policy=policy,
            maneuvers=len(group), total_time=float(np.sum([r["total_time_component"] for r in group])),
            total_settling_time=float(np.sum([r["T_settle"] for r in group])),
            elapsed_time=float(np.sum([r["end_time"] for r in group])),
            reconfiguration_count=sum(r["reconfiguration_time"] > 0.0 for r in group),
            total_reconfiguration_time=sum(r["reconfiguration_time"] for r in group),
            failures=sum(r["effective_fail"] for r in group),
            margin_violations=sum(r["margin_violation"] for r in group),
            box_exits=sum(r["box_exit"] for r in group), unsettled=sum(not r["settled"] for r in group)))
    lookup = {(r["sequence_id"], r["inertia_case"], r["policy"]): r for r in summary}
    for row in summary:
        for policy in ("N-T", "C-T6"):
            other = lookup.get((row["sequence_id"], row["inertia_case"], policy))
            row[f"total_time_minus_{policy}"] = row["total_time"]-other["total_time"] if other else np.nan
    return summary


def paired_differences(summary, left, right, scenario):
    """Return the signed total_time(left-right) [s] of the same scenario/sequence/inertia case."""
    lookup = {p: {(r["sequence_id"], r["inertia_case"]): r["total_time"] for r in summary
                  if r["policy"] == p and r["scenario"] == scenario} for p in (left, right)}
    if lookup[left].keys() != lookup[right].keys():
        raise ValueError(f"Unpaired sequence rows: {scenario}, {left}, {right}")
    return np.array([value-lookup[right][key] for key, value in lookup[left].items()])


def print_summary(rows, summary):
    """Print failure/violation counts, times per policy, and median/mean/max paired differences [s] per scenario."""
    print("Time definitions: total_time=sum(reconfiguration+T_settle) [literal specification]; "
          "total_settling_time=sum(T_settle) [reconfiguration counted once]; "
          "elapsed_time=sum(reconfiguration+plan+30 s tail).")
    for scenario in ("S1", "S2"):
        for policy in POLICIES:
            group = [r for r in summary if r["scenario"] == scenario and r["policy"] == policy]
            values = np.array([r["total_time"] for r in group])
            finite = values[np.isfinite(values)]
            print(f"{scenario} {policy}: sequences={len(group)}, finite={len(finite)}, "
                  f"total_time median={np.median(finite) if len(finite) else np.nan:.9f} s; "
                  f"failures={sum(r['failures'] for r in group)}, "
                  f"violations={sum(r['margin_violations'] for r in group)}, "
                  f"box_exits={sum(r['box_exits'] for r in group)}, "
                  f"unsettled={sum(r['unsettled'] for r in group)}")
        for left, right in COMPARISONS:
            values = paired_differences(summary, left, right, scenario)
            finite = values[np.isfinite(values)]
            statistics = (np.median(finite), np.mean(finite), np.max(finite)) if len(finite) else (np.nan,)*3
            print(f"{scenario} {left}-{right}: finite pairs={len(finite)}/{len(values)}; "
                  f"median={statistics[0]:.9f}, mean={statistics[1]:.9f}, max={statistics[2]:.9f} s")
    print(f"Rows={len(rows)}; sequence summaries={len(summary)}", flush=True)


def save_figure(summary, path):
    """Save the empirical CDFs of total sequence time and total reconfiguration time per scenario and policy as PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for column, scenario in enumerate(("S1", "S2")):
        for row_index, (field, label) in enumerate((("total_time", "Sum(reconfiguration + T_settle) [s]"),
                                                   ("total_reconfiguration_time", "Sum(reconfiguration) [s]"))):
            panel = panels[row_index, column]
            for policy in POLICIES:
                all_values = np.array([r[field] for r in summary
                                       if r["scenario"] == scenario and r["policy"] == policy])
                values = np.sort(all_values[np.isfinite(all_values)])
                if len(values):
                    panel.step(values, np.arange(1, len(values)+1)/len(values), where="post", marker="o",
                               label=f"{policy} ({len(values)}/{len(all_values)})")
            panel.set(title=scenario, xlabel=label, ylabel="Empirical CDF", ylim=(0.0, 1.05))
            panel.grid(alpha=0.25)
            panel.legend()
    fig.suptitle("T011 beta*: zero-mean disturbance, inertia cases 1/3\n"
                 "Literal total-time formula; T_settle already includes reconfiguration")
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


def main():
    """Reduce the run only with --quick; save the two given CSV files and one PNG."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="S1 1x3, S2 2x2, cases 1/3; 42 rows.")
    args = parser.parse_args()
    started = time.perf_counter()
    sequences = make_scenarios(args.quick)
    print(f"T011 quick={args.quick}; beta={t010.BETA_STAR_DEG:.10f} deg; policies={POLICIES}; "
          f"cases={CASE_IDS}; disturbance=zero_mean; seed={RANDOM_SEED}", flush=True)
    for scenario in ("S1", "S2"):
        group = [s for s in sequences if s.scenario == scenario]
        print(f"{scenario}: sequences={len(group)}; lengths={[len(s.maneuvers) for s in group]}", flush=True)
    print(f"psi={rcl.PSI_DEG} deg; sigma*={rcl.SIGMA_STAR} h0/rad; fail={rcl.SIGMA_FAIL} h0/rad; "
          f"kappa={rcl.KAPPA}; eta={rcl.ETA}; gradient_gain={GRADIENT_GAIN}; "
          f"DT={rcl.DT} s; tail={rcl.SETTLING_TAIL} s; family threshold={FAMILY_TOL} rad", flush=True)
    print("Assumptions: body-fixed zero-mean forcing; attitude reference reset only; "
          "19-ray cone; no gimbal acceleration limit; residual omega/delta are retained.", flush=True)
    rows, timings = run_sequences(sequences)
    summary = summarize(rows)
    print_summary(rows, summary)
    suffix = "_quick" if args.quick else ""
    paths = (ROOT / f"results/data/{OUTPUT_DATE}_t011_sequences{suffix}.csv",
             ROOT / f"results/data/{OUTPUT_DATE}_t011_summary{suffix}.csv",
             ROOT / f"results/figures/{OUTPUT_DATE}_t011{suffix}.png")
    write_csv(paths[0], rows)
    write_csv(paths[1], summary)
    save_figure(summary, paths[2])
    elapsed = time.perf_counter()-started
    print(f"Outputs: {[str(path.relative_to(ROOT)) for path in paths]}")
    print(f"Elapsed: total={elapsed:.3f} s; maps={timings['maps']:.3f} s; "
          f"online planning={timings['online_planning']:.3f} s; simulation={timings['simulation']:.3f} s")
    if args.quick:
        full = make_scenarios()
        axis_factor = len(unique_axes(full))/len(unique_axes(sequences))
        row_factor = sum(len(s.maneuvers) for s in full)/sum(len(s.maneuvers) for s in sequences)
        estimate = timings["maps"]*axis_factor+(timings["online_planning"]+timings["simulation"])*row_factor
        print(f"Full runtime estimate: maps x{axis_factor:.6f}, remaining work x{row_factor:.6f}: "
              f"{estimate:.3f} s ({estimate/60.0:.3f} min). Approximate: batching, horizons, "
              "and later baseline states can change runtime. Full mode was not run.", flush=True)


if __name__ == "__main__":
    main()
