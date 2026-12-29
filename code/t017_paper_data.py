"""T017 paper data, reusing T016 physics without changing its definitions.

Assumptions: nominal Wie inertia for maps; beta=beta*; no axis-limit fallback
for exceptional closed-form rays. Histories retain the simulation tail and
absolute arm clocks. Quick sequence 14 is the existing three-maneuver prefix.
"""

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.dont_write_bytecode = True

import t015_agility_demo as t015
import numpy as np

rcl, t013 = t015.rcl, t015.t013
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/data"
PREFIX = "20261212_t017_"
SOURCE_CSV = DATA / "20261211_t016_maneuvers.csv"
N_SPHERE = 2000
QUICK_N_SPHERE = 80
SEQUENCE_ID = 14
CLOSED_FACTOR = 0.975
GAIN_THRESHOLD = 1.2
REPLAY_RTOL = 1e-9
REPLAY_ATOL = 1e-10  # Native units of each numeric column.
REPLAY_EXCLUDED_COLUMNS = ("plan_time_s",)  # Measured wall-clock time.
END_FAMILY_TOL = 1.5e-6  # rad
CSV_FAMILY_TOL = 1.4e-6  # rad
DOMINANT_AXES = np.array([[0., 0., 1.], [1., -1., 0.], [1., 1., 0.]])
DOMINANT_AXES /= np.linalg.norm(DOMINANT_AXES, axis=1, keepdims=True)
RADIUS_NAMES = ("env", "exact", "closed", "sigma", "cone", "cap_mom", "A_mom")
OMEGA_NAMES = tuple(f"omega_{name}" for name in (*RADIUS_NAMES, "cap", "A"))
RATIO_NAMES = tuple(f"ratio_{name}_env" for name in RADIUS_NAMES[1:]) + ("ratio_cap_A",)
HISTORY_FIELDS = ("t", "error_deg", "momentum", "cap", "torque_error", "sigma",
                  "sigma_c", "reconfiguration", "delta", "omega", "sequence_id",
                  "sequence_arm", "arm", "segment")


def data_path(stem, quick=False, suffix=".npz"):
    """Input stem, quick flag and extension; return a T017 path [no units]."""
    return DATA / f"{PREFIX}{'quick_' if quick else ''}{stem}{suffix}"


def rate_from_radius(axis, radius):
    """Input eigenaxis [1], radius [h0]; return nominal body rate [deg/s]."""
    return np.rad2deg(t015.H0_WIE * radius / np.linalg.norm(t015.J_WIE @ t015.unit(axis)))


def top_radius(direction):
    """Input body momentum direction [1]; return specified closed top radius [h0]."""
    p = DOMINANT_AXES @ t015.unit(direction)
    i = int(np.argmax(np.abs(p)))
    j, ell = [k for k in range(3) if k != i]
    s = np.sin(t015.BETA_STAR_RAD)
    return float(4*s*abs(p[i]) / np.sqrt(
        (p[i]**2 + 2*s*s*p[j]**2)*(p[i]**2 + 2*s*s*p[ell]**2)))


def direction_metrics(direction):
    """Input momentum direction [1]; return radii [h0] and explicit error text.

    Use inside wie_context so member transforms use exact beta*. Independent
    calculations continue after an exception; no invalid row enters statistics.
    """
    d = t015.unit(direction)
    mode = int(rcl.nearest_axis_pair(d))
    row = dict(mode=mode, t_top=top_radius(d))
    row.update({f"r_{name}": np.nan for name in RADIUS_NAMES})
    row.update(r_exact_0=np.nan, r_exact_1=np.nan, r_sigma_0=np.nan,
               r_sigma_1=np.nan, hull_radius=np.nan, envelope_kind="")
    errors = []
    for member, gamma in enumerate(np.deg2rad(rcl.MODE_PAIR_GAMMAS_DEG[mode])):
        try:
            exact, sigma = t013.closed_form_radii(t013.member_direction(d, gamma))
            if not np.all(np.isfinite([exact, sigma])) or min(exact, sigma) <= 0:
                raise ValueError("Nonpositive or nonfinite central radius")
            row[f"r_exact_{member}"], row[f"r_sigma_{member}"] = exact, sigma
        except Exception as exc:
            errors.append(f"center member {member}: {type(exc).__name__}: {exc}")
    row["r_exact"] = float(np.max([row["r_exact_0"], row["r_exact_1"]]))
    row["r_sigma"] = float(np.max([row["r_sigma_0"], row["r_sigma_1"]]))
    row["r_closed"] = CLOSED_FACTOR * row["t_top"]
    try:
        pair = t015.m_pair_radii(d)
        if pair.exceptions:
            raise ValueError(json.dumps(pair.exceptions, sort_keys=True))
        row["r_cone"] = float(np.max(pair.minima))
        row["r_cap_mom"] = rcl.KAPPA * row["r_cone"]
    except Exception as exc:
        errors.append(f"cone: {type(exc).__name__}: {exc}")
    row["r_A_mom"] = rcl.KAPPA * t015.R_A
    try:
        radius, hull, kind = t015.envelope_reach(d)
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Nonpositive or nonfinite envelope radius")
        row.update(r_env=radius, hull_radius=hull, envelope_kind=kind)
    except Exception as exc:
        errors.append(f"envelope: {type(exc).__name__}: {exc}")
    row["error"] = "; ".join(errors)
    return row


def map_row(axis):
    """Input eigenaxis [1]; return map row [kg m², h0, deg/s, dimensionless]."""
    axis = t015.unit(axis)
    j_norm = float(np.linalg.norm(t015.J_WIE @ axis))
    d = -t015.J_WIE @ axis / j_norm
    with t015.wie_context():
        row = direction_metrics(d)
    row.update(zip(("axis_x", "axis_y", "axis_z"), axis))
    row.update(zip(("d_x", "d_y", "d_z"), d))
    row["J_norm"] = j_norm
    row["cap"], row["rate_limited"] = (t015.planning_cap(axis, row["r_cone"])
        if np.isfinite(row["r_cone"]) else (np.nan, False))
    row["cap_A"], row["rate_limited_A"] = t015.planning_cap(axis, t015.R_A)
    for name in RADIUS_NAMES:
        row[f"omega_{name}"] = float(rate_from_radius(axis, row[f"r_{name}"]))
    row["omega_cap"] = float(rate_from_radius(axis, row["cap"]))
    row["omega_A"] = float(rate_from_radius(axis, row["cap_A"]))
    for name in RADIUS_NAMES[1:]:
        row[f"ratio_{name}_env"] = row[f"r_{name}"] / row["r_env"]
    row["ratio_cap_A"] = row["omega_cap"] / row["omega_A"]
    return row


def parameter_lines(command, quick):
    """Input command and quick flag; return parameter text with physical units."""
    return [f"T017 {command}; quick={quick}; profile=robust; sequence_id={SEQUENCE_ID}",
        f"J_WIE [kg m^2]={t015.J_WIE.tolist()}; h0={t015.H0_WIE} N m s",
        f"beta={t015.BETA_STAR_RAD} rad; KAPPA={rcl.KAPPA}; sigma_star={rcl.SIGMA_STAR} h0/rad",
        f"psi={rcl.PSI_DEG} deg; rays=19; R_A={t015.R_A} h0; body_rate_limit={t015.OMEGA_LIMIT_DEG} deg/s",
        f"envelope_starts={t015.ENVELOPE_STARTS}; seed={t015.SEED}; closed_factor={CLOSED_FACTOR}",
        f"N_SPHERE={QUICK_N_SPHERE if quick else N_SPHERE}; hemisphere=axis_z>=0",
        f"maneuvers={t015.QUICK_MANEUVERS if quick else t015.N_MANEUVERS}; arms={t015.ARMS}; DT={rcl.DT} s",
        "Map radii: h0; map rates: deg/s; ratios: dimensionless; exceptional axes excluded from all statistics."]


def finish_summary(stem, quick, lines):
    """Input output stem, quick flag and text; write summary and print it [no units]."""
    text = "\n".join(lines) + "\n"
    data_path(stem + "_summary", quick, ".txt").write_text(text, encoding="utf-8")
    print(text, end="", flush=True)


def run_map(quick=False):
    """Input quick flag; save hemisphere arrays/CSV/statistics and return rows [map units]."""
    lines = parameter_lines("map", quick)
    print("\n".join(lines), flush=True)
    started = time.perf_counter()
    sphere = rcl.fibonacci_sphere(QUICK_N_SPHERE if quick else N_SPHERE)
    axes = sphere[sphere[:, 2] >= 0]
    rows = []
    for index, axis in enumerate(axes):
        rows.append(map_row(axis))
        if (index + 1) % 10 == 0:
            print(f"Map axes {index+1}/{len(axes)}; elapsed={time.perf_counter()-started:.3f} s", flush=True)
    DATA.mkdir(parents=True, exist_ok=True)
    t015.write_csv(data_path("map", quick, ".csv"), rows)
    arrays = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    arrays.update(axis=axes, d=np.column_stack([arrays[f"d_{k}"] for k in "xyz"]))
    np.savez_compressed(data_path("map", quick), **arrays)
    valid = [row for row in rows if not row["error"]]
    lines += [f"axes={len(rows)}; valid_axes={len(valid)}; exception_axes={len(rows)-len(valid)}",
              "Statistics: min / p10 / median / p90 / max"]
    for key in (*OMEGA_NAMES, *RATIO_NAMES):
        values = np.percentile([row[key] for row in valid], [0, 10, 50, 90, 100]) if valid else np.full(5, np.nan)
        lines.append(f"{key}: " + " / ".join(f"{v:.12g}" for v in values))
    for key in ("rate_limited", "rate_limited_A"):
        lines.append(f"{key}_fraction={np.mean([r[key] for r in valid]) if valid else np.nan:.12g}")
    fraction = np.mean([r["omega_cap"] >= GAIN_THRESHOLD*r["omega_A"] for r in valid]) if valid else np.nan
    lines += [f"omega_cap >= {GAIN_THRESHOLD} * omega_A fraction={fraction:.12g}",
              f"elapsed_s={time.perf_counter()-started:.6f}"]
    finish_summary("map", quick, lines)
    return rows


def read_csv(path):
    """Input CSV path; return unmodified string rows [source column units]."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def compare_replay(actual_path, reference_path=SOURCE_CSV):
    """Input replay/reference CSV paths; return revised V4 report [ratios are unitless].

    Exclude only plan_time_s. Numeric differences must not exceed
    REPLAY_RTOL*max(abs(a), abs(b)) + REPLAY_ATOL in each column's native units.
    Paired NaNs or paired empty values agree; strings require exact equality.
    The relative difference is diagnostic only; tolerance ratio <= 1 passes.
    """
    actual = read_csv(actual_path)
    expected = [r for r in read_csv(reference_path) if int(r["sequence_id"]) == SEQUENCE_ID]
    key = lambda row: (int(row["sequence_id"]), int(row["maneuver_index"]), row["arm"])
    a, b = {key(r): r for r in actual}, {key(r): r for r in expected}
    report = dict(actual_rows=len(actual), expected_rows=len(expected),
                  structure_match=(len(a) == len(actual) == len(b) == len(expected)
                                   and a.keys() == b.keys()),
                  string_mismatches=0, numeric_mismatches=0, max_relative_difference=0.0,
                  max_tolerance_ratio=0.0, excluded_columns=list(REPLAY_EXCLUDED_COLUMNS),
                  mismatch_columns=[])
    columns = set()
    for identity in a.keys() & b.keys():
        if a[identity].keys() != b[identity].keys():
            report["structure_match"] = False
        for field in a[identity].keys() & b[identity].keys():
            if field in REPLAY_EXCLUDED_COLUMNS:
                continue
            left, right = a[identity][field], b[identity][field]
            try:
                x, y = float(left), float(right)
            except (ValueError, TypeError):
                if left != right:
                    report["string_mismatches"] += 1
                    columns.add(field)
                continue
            if x == y or (np.isnan(x) and np.isnan(y)):
                relative, tolerance_ratio, matches = 0.0, 0.0, True
            elif np.isfinite(x) and np.isfinite(y):
                difference = abs(x-y)
                scale = max(abs(x), abs(y))
                tolerance = REPLAY_RTOL*scale + REPLAY_ATOL
                relative = difference/scale
                tolerance_ratio = difference/tolerance
                matches = difference <= tolerance
            else:
                relative, tolerance_ratio, matches = np.inf, np.inf, False
            report["max_relative_difference"] = max(report["max_relative_difference"], relative)
            report["max_tolerance_ratio"] = max(report["max_tolerance_ratio"], tolerance_ratio)
            if not matches:
                report["numeric_mismatches"] += 1
                columns.add(field)
    report["mismatch_columns"] = sorted(columns)
    report["passed"] = (report["structure_match"] and report["string_mismatches"] == 0
                        and report["numeric_mismatches"] == 0)
    return report


def history_arrays(histories):
    """Input per-arm segments; return pickle-free NPZ arrays [s, deg, h0, rad, rad/s].

    Keys are ARM_segNN_FIELD; segment numbers are one-based maneuver indices.
    sigma/sigma_c are h0/rad; torque_error is N m; IDs have no units.
    """
    arrays = dict(arms=np.asarray(list(histories)), sequence_id=np.array(SEQUENCE_ID))
    for arm, segments in histories.items():
        arrays[f"{arm}_segments"] = np.arange(1, len(segments)+1)
        for number, segment in enumerate(segments, 1):
            for field in HISTORY_FIELDS:
                values = ([number]*len(segment) if field == "segment" else [h[field] for h in segment])
                arrays[f"{arm}_seg{number:02d}_{field}"] = np.asarray(values)
    return arrays


def end_family_report(arrays, rows):
    """Input history arrays and CSV rows; return M endpoint V4 checks [rad, s]."""
    distances, time_errors, csv_distances = [], [], []
    for number in arrays["M_segments"]:
        stem = f"M_seg{int(number):02d}_"
        row = next(r for r in rows if r["arm"] == "M" and int(r["maneuver_index"]) == number)
        distances.append(t015.t011.family_projection(arrays[stem+"delta"][-1])[1])
        time_errors.append(abs(float(arrays[stem+"t"][-1])-float(row["sequence_time_end"])))
        csv_distances.append(float(row["end_family_distance"]))
    maximum = float(max(distances))
    csv_maximum = float(max(csv_distances))
    return dict(max_endpoint_family_distance_rad=maximum, max_csv_family_distance_rad=csv_maximum,
                max_endpoint_time_error_s=float(max(time_errors)),
                passed=maximum <= END_FAMILY_TOL and csv_maximum <= CSV_FAMILY_TOL
                       and max(time_errors) == 0.0)


def run_seq14(quick=False):
    """Input quick flag; save existing seq14 replay and expanded histories [source units]."""
    lines = parameter_lines("seq14", quick)
    print("\n".join(lines), flush=True)
    started = time.perf_counter()
    original = t015.BatchRecorder.save_sample

    def save_sample(recorder, state, times, metrics, active, reconfiguration=False):
        """Input original recorder/state [rad, rad/s, s]; append copied state fields; return None."""
        original(recorder, state, times, metrics, active, reconfiguration)
        for index in np.flatnonzero(recorder.record & active):
            arm = str(recorder.arms[index])
            recorder.history[index][-1].update(delta=state[index, 7:].copy(),
                omega=state[index, 4:7].copy(), sequence_id=SEQUENCE_ID,
                arm=arm, sequence_arm=f"{SEQUENCE_ID}:{arm}")

    with patch.object(t015.BatchRecorder, "save_sample", save_sample):
        rows, histories, timings = t015.run_sequences(
            t015.make_scenarios(quick, [SEQUENCE_ID]), profile="robust")
    DATA.mkdir(parents=True, exist_ok=True)
    csv_path = data_path("seq14_maneuvers", quick, ".csv")
    t015.write_csv(csv_path, rows)
    arrays = history_arrays(histories)
    np.savez_compressed(data_path("seq14_histories", quick), **arrays)
    lines += [f"rows={len(rows)}; recorded_arms={list(histories)}; timings_s={timings}",
              "History schema: ARM_segNN_FIELD; one-based segment numbers; absolute arm time [s]; unwrapped delta [rad]; body omega [rad/s].",
              "V4 full replay: NOT RUN (quick prefix)" if quick else
              "V4 full replay: " + json.dumps(compare_replay(csv_path), sort_keys=True),
              "M endpoint check: " + json.dumps(end_family_report(arrays, rows), sort_keys=True),
              f"elapsed_s={time.perf_counter()-started:.6f}"]
    finish_summary("seq14", quick, lines)
    return rows, arrays


def main(argv=None):
    """Input optional CLI strings; generate selected data files; return None [no units]."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("map", "seq14"):
        commands.add_parser(name).add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    (run_map if args.command == "map" else run_seq14)(args.quick)


if __name__ == "__main__":
    main()
