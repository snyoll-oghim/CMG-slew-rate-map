"""T013: histories of representative T010/T012 runs and the T008 G-family repeated at beta*.

Units: rad, s, h0=50 N m s, margin h0/rad, torque N m.
Assumptions: representative samples are the lower medians of the full source CSV files. quick uses the same
representative single slew and six-slew sequence; only the G-family is the T008 quick set.
Histories hold 0.1 s samples and end points. Exact minima/maxima are in the run rows of the
metadata; reconfigurations are interpolated between the start point and the ends of the straight pieces.
"""

import argparse
from contextlib import contextmanager, nullcontext
import csv
from dataclasses import dataclass
import json
import sys
import time
from unittest.mock import patch

sys.dont_write_bytecode = True
from paper_figures import common
import numpy as np
from scipy.optimize import brentq
import robust_closed_loop as rcl
import t008_null_baseline_check as t008
import t010_single_maneuver_check as t010
import t011_sequence_check as t011
import t012_sequence_return_check as t012

DATA = common.DATA
PREFIX = "20261201_t013_"
FIGURE_PREFIX = "20261201_paper_"
SINGLE_SOURCE = DATA / "20261130_t010_closed_loop.csv"
SEQUENCE_SOURCE = DATA / "20261130_t012_sequences.csv"
SUMMARY_SOURCE = DATA / "20261130_t012_summary.csv"
MODE_SOURCE = DATA / "20261129_t008_g_family.csv"
SINGLE_ARMS = ("C3*", "N*")
SEQUENCE_POLICIES = ("C-NT", "N-T", "N-TR")
SINGLE_COUNT, SINGLE_RANK = 48, 23
SEQUENCE_COUNT, SEQUENCE_RANK = 8, 3
CASE_ID = 1
SINGLE_THETA_DEG = 180.0
SCALAR_ATOL = 1e-9
TORQUE_ATOL = 1e-6  # N m
MARGIN_ROOT_XTOL = 1e-15  # rad
BOUNDARY_ROUNDING = 1e-12  # rounding tolerance of |sin| at the lateral face
VECTOR_COMPONENTS = {"omega": "xyz", "H": "xyz", "delta": "1234", "delta_dot": "1234"}
COMPARISON_FIELDS = ("T_settle", "min_sigma", "min_sigma_c", "max_torque_error", "end_return_rad")


def read_rows(path):
    """Read a source CSV without conversion."""
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def lower_median(rows, labels, label_field, id_field, value_field, count, rank):
    """Accept only complete pairs; return the fixed ranking in ascending (difference, identifier)."""
    pairs = {label: {} for label in labels}
    for row in rows:
        label = row[label_field]
        if label not in pairs:
            continue
        key = int(row[id_field]) if id_field == "axis_index" else row[id_field]
        if key in pairs[label]:
            raise ValueError(f"Duplicate selection row: {label}, {key}")
        pairs[label][key] = float(row[value_field])
    left, right = (pairs[label] for label in labels)
    if left.keys() != right.keys() or len(left) != count:
        raise ValueError(f"Expected {count} complete pairs for {id_field}.")
    ordered = sorted((value-right[key], key) for key, value in left.items())
    if not all(np.isfinite(value) for value, _ in ordered):
        raise ValueError("Nonfinite selection difference; no sample is silently discarded.")
    difference, selected = ordered[rank]
    return selected, difference


def select_single(path=SINGLE_SOURCE):
    """Return axis number 23, counted from 0, of the 48 pairs of T010 case 1 at 180 deg."""
    rows = [r for r in read_rows(path) if int(r["inertia_case"]) == CASE_ID
            and float(r["theta_deg"]) == SINGLE_THETA_DEG]
    return lower_median(rows, SINGLE_ARMS, "arm", "axis_index", "T_settle", SINGLE_COUNT, SINGLE_RANK)


def select_sequence(path=SUMMARY_SOURCE):
    """Return sequence number 3, counted from 0, of the eight pairs of T012 S2 case 1."""
    rows = [r for r in read_rows(path) if r["row_type"] == "sequence" and r["scenario"] == "S2"
            and int(r["inertia_case"]) == CASE_ID]
    return lower_median(rows, SEQUENCE_POLICIES[:2], "policy", "sequence_id", "total_time",
                        SEQUENCE_COUNT, SEQUENCE_RANK)


@dataclass
class RecordedRun:
    """Hold the rows/plans/final states of the original call and the full history of the selected row."""

    plan: rcl.Plan
    row: dict
    final_state: np.ndarray
    history: dict
    r_center: float = np.nan
    r_closed: float = np.nan
    r_sigma_closed: float = np.nan
    member_direction: np.ndarray | None = None


@contextmanager
def capture_runs():
    """Record each row of the same batch without changing the T010/T012 code.

    Assumption: the calculation is sequential. A two-row MP batch is evaluated once more with only
    history_row changed. The original batch shape and the plan/state continuation are kept.
    """
    original = rcl.simulate_batch
    recorded = []

    def capture(plans, case_ids, inertias, **options):
        primary = None
        for index in range(len(plans)*len(case_ids)):
            batch = original(plans, case_ids, inertias, **options,
                             record_example=True, full_history=True, history_row=index)
            if primary is None:
                primary = batch
            else:
                if batch.final_state.tobytes() != primary.final_state.tobytes():
                    raise AssertionError("Recording a different row changed the final state.")
            recorded.append(RecordedRun(plans[index//len(case_ids)], primary.rows[index],
                                        primary.final_state[index].copy(), batch.history))
        return primary

    with patch.object(rcl, "simulate_batch", capture):
        yield recorded


def member_direction(direction, gamma):
    """Get S from P,b of MEMBER and the Jacobian, and map a body direction to the original member coordinates.

    H(P delta+b)=S H(delta), so A(b) P T=S A(0) T.
    This also covers the momentum sign reversal of the gamma+pi member.
    """
    indices = np.flatnonzero(np.abs(rcl.cmg.wrap(gamma-rcl.MEMBER_GAMMAS)) <= rcl.MEMBER_GAMMA_ATOL)
    if len(indices) != 1:
        raise ValueError("The selected gamma must identify one Guo member.")
    index = int(indices[0])
    permutation, offset = rcl.MEMBER_PERMUTATIONS[index], rcl.MEMBER_OFFSETS[index]
    np.testing.assert_allclose(rcl.member_coordinates(rcl.family(gamma), gamma),
                               np.zeros(3), rtol=0.0, atol=1e-12)
    base = rcl.cmg.jacobian(np.zeros(4)) @ rcl.CONSTRAINT_T
    mapped = rcl.cmg.jacobian(offset) @ permutation @ rcl.CONSTRAINT_T
    rotation = np.linalg.solve(base.T, mapped.T).T
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-12)
    return rotation.T @ direction


def closed_form_radii(direction):
    """Geometric radius and sigma_c=0.2 margin radius along the selected member direction at beta* [h0]."""
    library = common.wlib()
    d = np.asarray(direction, dtype=float).copy()
    if d[2] < 0.0:
        d *= np.array([1.0, -1.0, -1.0])
    r_closed, kind, phi_c = library.reach(d)
    if kind in ("axis", "plane"):
        raise ValueError("The selected direction must have nonzero axial and planar components.")
    r_d = np.hypot(d[0], d[1])
    lam, theta = d[2]/r_d, np.arctan2(d[1], d[0])
    basis = rcl.CONSTRAINT_T @ np.diag([0.5, 1.0/np.sqrt(2.0), 1.0/np.sqrt(2.0)])

    def margin(phi):
        """Smallest singular value [h0/rad] of the closed-form lift x=(phi, asin U, asin V)."""
        _, _, _, u, v = library.parts(phi, lam, theta)
        excess = np.maximum(np.abs(u), np.abs(v))-1.0
        if np.any(excess > BOUNDARY_ROUNDING):
            index = int(np.argmax(excess))
            raise ValueError(
                f"Lateral-face rounding exceeds {BOUNDARY_ROUNDING}: index={index}, "
                f"phi={np.asarray(phi).flat[index]:.17g}, U={np.asarray(u).flat[index]:.17g}, "
                f"V={np.asarray(v).flat[index]:.17g}, excess={np.asarray(excess).flat[index]:.17g}")
        u, v = np.clip(u, -1.0, 1.0), np.clip(v, -1.0, 1.0)
        coordinates = np.stack((phi, np.arcsin(u), np.arcsin(v)), axis=-1)
        delta = coordinates @ rcl.CONSTRAINT_T.T
        return np.linalg.svd(rcl.cmg.jacobian(delta) @ basis, compute_uv=False)[..., -1]

    # phi=0 is evaluated with the lift at the origin, which is continuous, to avoid 0/0 in parts.
    def residual(phi):
        sigma = (np.linalg.svd(rcl.cmg.jacobian(np.zeros(4)) @ basis, compute_uv=False)[-1]
                 if phi == 0.0 else margin(phi))
        return sigma-rcl.SIGMA_STAR

    scan = np.append(library.PHI_SCAN[library.PHI_SCAN < phi_c], phi_c)
    with t010.beta_context(t010.BETA_STAR_RAD):
        below = np.flatnonzero(margin(scan) < rcl.SIGMA_STAR)
        if not len(below):
            return float(r_closed), float(r_closed)
        first = int(below[0])
        lower = scan[first-1] if first else 0.0
        phi_sigma = brentq(residual, lower, scan[first], xtol=MARGIN_ROOT_XTOL)
    return float(r_closed), float(library.parts(phi_sigma, lam, theta)[0]/r_d)


def run_single(axis_index=None):
    """Call the T010 plan and run functions unchanged for one selected axis."""
    if axis_index is None:
        axis_index = select_single()[0]
    axes, selected, weights, strata, _ = t010.select_experiment()
    keep = np.flatnonzero(selected == axis_index)
    if len(keep) != 1:
        raise ValueError(f"Missing T010 axis: {axis_index}")
    sample = axes[keep], selected[keep], weights[keep], strata[keep], (SINGLE_THETA_DEG,)
    maps, plans = t010.build_experiment(sample)
    ids, inertias, _ = t010.experiment_inertias()
    case = ids == CASE_ID
    with capture_runs() as runs:
        for arm in SINGLE_ARMS:
            t010.run_arms(plans, (arm,), ids[case], inertias[case])
    with t010.beta_context(t010.BETA_STAR_RAD):
        for run in runs:
            reach_map = maps[t010.ARM_MAPS[run.row["arm"]]]
            gamma_index = int(np.argmin(np.abs(rcl.cmg.wrap(reach_map.gammas-run.plan.gamma))))
            run.r_center = float(reach_map.center.r_reach[0, gamma_index])
            if run.row["arm"] == "C3*":
                run.member_direction = member_direction(reach_map.directions[0], run.plan.gamma)
                run.r_closed, run.r_sigma_closed = closed_form_radii(run.member_direction)
    return runs


def run_sequence(sequence_id=None):
    """Record three policies of one S2 sequence with the absolute time and state continuation of T012."""
    if sequence_id is None:
        sequence_id = select_sequence()[0]
    sequence = next(s for s in t011.make_scenarios() if s.sequence_id == sequence_id)
    with capture_runs() as runs:
        t012.run_sequences([sequence], SEQUENCE_POLICIES, [CASE_ID], disturbance_mode="zero_mean")
    return runs


def run_mode_rule(quick=False, beta_rad=t010.BETA_STAR_RAD):
    """Run the T008 G-family and the fixed GC regression with the same function. None is the original beta."""
    context = nullcontext() if beta_rad is None else t010.beta_context(beta_rad)
    with context:
        plans, metadata = t008.g_family_plans(quick)
        cases = np.array(t008.QUICK_G_CASE_IDS if quick else t008.G_CASE_IDS)
        inertias = np.array([rcl.J0 if case == 1 else rcl.J0+rcl.DELTA_J_GUO for case in cases])
        rows = t008.run_g_family(plans, metadata, cases, inertias)
        rows.extend(t008.run_regressions())
    return rows


def comparison_key(row):
    """Return the unique key of the original and repeated T010/T012/T008 rows."""
    if "policy" in row:
        return row["sequence_id"], row["policy"], int(row["maneuver_index"]), int(row["inertia_case"])
    return row["arm"], int(row["axis_index"]), float(row["theta_deg"]), int(row["inertia_case"])


def compare_rows(rows, path, fields=COMPARISON_FIELDS, require_match=True):
    """Print actual and original values side by side. Repeats at the same beta are checked with fixed tolerances."""
    previous = {comparison_key(row): row for row in read_rows(path)}
    maximum = {field: 0.0 for field in fields}
    for row in rows:
        key = comparison_key(row)
        old = previous[key]
        values = []
        for field in fields:
            actual = np.nan if row.get(field) in (None, "") else float(row[field])
            expected = np.nan if old.get(field) in (None, "") else float(old[field])
            values.append(f"{field}={actual:.17g}/{expected:.17g}")
            if require_match:
                np.testing.assert_allclose(actual, expected, rtol=0.0, equal_nan=True,
                    atol=TORQUE_ATOL if field == "max_torque_error" else SCALAR_ATOL,
                    err_msg=f"{path.name}: {key}, {field}")
            if np.isfinite(actual) and np.isfinite(expected):
                maximum[field] = max(maximum[field], abs(actual-expected))
        print(f"Compare actual/reference {key}: " + "; ".join(values), flush=True)
    print(f"Compared {len(rows)} rows against {path.name}; max absolute differences={maximum}; "
          f"require_match={require_match}", flush=True)
    return maximum


def output_paths(quick=False):
    """Return the five allowed CSV paths, with the quick suffix."""
    suffix = "_quick" if quick else ""
    return {name: DATA / f"{PREFIX}{'mode_rule' if name == 'mode_rule' else 'hist_'+name}{suffix}.csv"
            for name in ("single", "sequence", "meta", "reconfiguration", "mode_rule")}


def export_histories(single, sequence, quick=False):
    """Split the vector columns and save reconfiguration points/run metadata in separate CSV files."""
    paths = output_paths(quick)
    metadata, reconfiguration = [], []
    for kind, runs in (("single", single), ("sequence", sequence)):
        samples = []
        for run in runs:
            row = run.row
            label = row.get("arm", row.get("policy"))
            maneuver = int(row.get("maneuver_index", 1))
            run_id = f"{kind}-{row.get('sequence_id', row['axis_index'])}-{label}-{maneuver}"
            identity = dict(run_id=run_id, law=row["steering"] if kind == "single" else
                            ("constrained" if label.startswith("C-") else "mp"),
                            arm=row.get("arm", ""), policy=row.get("policy", ""), maneuver_index=maneuver)
            for index, t in enumerate(run.history["t"]):
                sample = dict(identity, t=float(t))
                for key, values in run.history.items():
                    if key in ("t", "reconfiguration"):
                        continue
                    if key in VECTOR_COMPONENTS:
                        sample.update({f"{key}_{c}": float(values[index, j])
                                       for j, c in enumerate(VECTOR_COMPONENTS[key])})
                    else:
                        sample[key] = float(values[index])
                samples.append(sample)
            for index, point in enumerate(run.history["reconfiguration"]):
                reconfiguration.append(dict(identity, point_index=index, t=float(point[0]),
                    **{f"delta_{j+1}": float(point[j+1]) for j in range(4)}))
            meta = dict(row, **{k: v for k, v in identity.items() if k not in row}, kind=kind,
                        r_closed=run.r_closed, r_sigma_closed=run.r_sigma_closed, r_center=run.r_center,
                        final_state=json.dumps(run.final_state.tolist()),
                        history_interval=rcl.HISTORY_STRIDE*rcl.DT,
                        source_csv=(SINGLE_SOURCE if kind == "single" else SEQUENCE_SOURCE).name)
            meta["maneuver_start"] = float(run.history["t"][0])
            meta["reconfiguration_start"] = float(run.history["reconfiguration"][0, 0])
            if run.member_direction is not None:
                meta.update({f"member_d_{c}": float(run.member_direction[j]) for j, c in enumerate("xyz")})
            metadata.append(meta)
        common.write_csv(paths[kind], samples)
        print(f"Wrote {paths[kind].name}: {len(samples)} rows", flush=True)
    common.write_csv(paths["meta"], metadata)
    common.write_csv(paths["reconfiguration"], reconfiguration)
    print(f"Wrote metadata={len(metadata)}, reconfiguration points={len(reconfiguration)}", flush=True)
    return paths


def main():
    """Compute only when called explicitly; figures are made from the saved CSV files only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="same representative histories; quick set for the T008 G-family only")
    args = parser.parse_args()
    started = time.perf_counter()
    axis, single_d = select_single()
    sequence, sequence_d = select_sequence()
    print(f"T013 quick={args.quick}; beta*={t010.BETA_STAR_DEG:.12f} deg; case={CASE_ID}; "
          f"DT={rcl.DT} s; history stride={rcl.HISTORY_STRIDE}; tail={rcl.SETTLING_TAIL} s; "
          f"sigma*={rcl.SIGMA_STAR} h0/rad; eta={rcl.ETA}; kappa={rcl.KAPPA}; "
          f"null gain={t010.GRADIENT_GAIN}; disturbance single=guo, sequence=zero_mean", flush=True)
    print(f"Single: axis_index={axis}; theta={SINGLE_THETA_DEG} deg; arms={SINGLE_ARMS}; "
          f"rank={SINGLE_RANK}/{SINGLE_COUNT}; d={single_d:.17g} s", flush=True)
    print(f"Sequence: {sequence}; policies={SEQUENCE_POLICIES}; 6 maneuvers; "
          f"rank={SEQUENCE_RANK}/{SEQUENCE_COUNT}; d={sequence_d:.17g} s", flush=True)
    print(f"T008 G: axes={t008.QUICK_G_AXIS_COUNT if args.quick else t008.G_AXIS_COUNT}; "
          f"angles={t008.QUICK_G_THETA_DEG if args.quick else t008.G_THETA_DEG}; "
          f"cases={t008.QUICK_G_CASE_IDS if args.quick else t008.G_CASE_IDS}; arms={t008.G_ARMS}; GC-I/GC-N included",
          flush=True)
    single = run_single(axis)
    compare_rows([run.row for run in single], SINGLE_SOURCE)
    constrained = single[0]
    gap = constrained.r_sigma_closed-constrained.r_center
    print(f"Radius: r_closed={constrained.r_closed:.17g}, r_sigma_closed={constrained.r_sigma_closed:.17g}, "
          f"r_center={constrained.r_center:.17g}, "
          f"gap={gap:.17g} h0; gamma={constrained.row['gamma_deg']:.17g} deg", flush=True)
    radius_pass = (constrained.r_sigma_closed <= constrained.r_closed+1e-12
                   and constrained.r_center <= constrained.r_sigma_closed+1e-9
                   and gap <= 0.003)
    print(f"V8 {'PASS' if radius_pass else 'FAIL'}: required r_sigma_closed <= r_closed+1e-12, "
          "r_center <= r_sigma_closed+1e-9, r_sigma_closed-r_center <= 0.003 h0; "
          "sigma*=0.2 h0/rad.", flush=True)
    sequence_runs = run_sequence(sequence)
    compare_rows([run.row for run in sequence_runs], SEQUENCE_SOURCE,
                 fields=("T_settle", "min_sigma", "max_torque_error"))
    paths = export_histories(single, sequence_runs, args.quick)
    g_started = time.perf_counter()
    mode_rows = run_mode_rule(args.quick)
    g_seconds = time.perf_counter()-g_started
    compare_rows(mode_rows, MODE_SOURCE, fields=COMPARISON_FIELDS[:-1], require_match=False)
    common.write_csv(paths["mode_rule"], mode_rows)
    from paper_figures import figure9, figure10
    figure9.make(quick=args.quick)
    figure10.make(quick=args.quick)
    elapsed = time.perf_counter()-started
    # Assumption: conservative estimate with batch cost linear in the number of rows; the full run is not made here.
    full_rows = len(t008.G_ARMS)*t008.G_AXIS_COUNT*len(t008.G_THETA_DEG)*len(t008.G_CASE_IDS)+len(t008.REGRESSION_ARMS)
    estimate = elapsed-g_seconds+g_seconds*full_rows/len(mode_rows)
    print(f"Elapsed: {elapsed:.3f} s; G-family elapsed: {g_seconds:.3f} s", flush=True)
    print(f"Non-quick estimate (linear G row scaling, not measured): {estimate:.3f} s "
          f"({estimate/60.0:.3f} min); G rows {len(mode_rows)} -> {full_rows}", flush=True)
    print("Limitations: histories are 0.1 s samples plus endpoints; exact extrema are in run metadata. "
          "Reconfiguration uses straight interpolation between recorded segment endpoints.", flush=True)
    if not radius_pass:
        raise SystemExit("V8 FAILED; histories/figures saved for review; fixed tolerance unchanged.")


if __name__ == "__main__":
    main()
