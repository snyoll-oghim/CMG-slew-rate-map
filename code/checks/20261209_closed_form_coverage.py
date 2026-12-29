"""How much of direction space the closed-form radius t_top covers (beta*, h0 = 1).

Question (2026-12-09): before re-framing the paper as a pre-maneuver check, measure over the
whole sphere of momentum directions d where the closed form t_top (paper Eq. ttop) gives the
radial reach of the mode chosen by the nearest-dominant-axis rule, and how far off it is elsewhere.

Inputs : number of Fibonacci directions (command-line, default 20000, same sample as the paper).
Outputs: results/data/20261209_closed_form_coverage.csv (one row per direction),
         results/data/20261209_closed_form_coverage_summary.txt (printed summary).
Units  : momentum in h0 (rotor angular momentum = 1), angles in rad unless named *_deg.

Assumptions
- beta = beta* = arccos(1/sqrt(3)) exactly (c^2 = 1/3); the three modes are then related by R_+-.
- Radial reach r(d) of the base member uses the verified library 20261129_wlib.reach
  (scan + brentq on E and on the lateral-face margin; parameter box included).
- Member k produces H = S_k F(x), so its reach in direction d is r(S_k^T d).
- Fibonacci points are close to uniform in solid angle, so point fractions estimate area fractions.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
wlib = __import__("20261129_wlib")

S = np.sqrt(2.0 / 3.0)                      # sin(beta*)
BETA_STAR_DEG = np.degrees(np.arccos(1.0 / np.sqrt(3.0)))
CONE_LAMBDA2 = 0.5                          # cone condition lambda^2 >= 1/2 (paper Sec. IV)
CONE_HALF_ANGLE_DEG = np.degrees(np.arctan(np.sqrt(2.0)))
DEFAULT_COUNT = 20000                       # paper sample size
RATIO_LEVELS = (0.999, 0.99, 0.98, 0.95)    # reported shortfall levels of r/t_top
R_PLUS = np.array([[0.5, -0.5, 1 / np.sqrt(2)], [0.5, -0.5, -1 / np.sqrt(2)], [1 / np.sqrt(2), 1 / np.sqrt(2), 0.0]])
R_MINUS = np.array([[0.5, 0.5, 1 / np.sqrt(2)], [-0.5, -0.5, 1 / np.sqrt(2)], [1 / np.sqrt(2), -1 / np.sqrt(2), 0.0]])
# Modes in the order of their dominant axes z, (1,-1,0)/sqrt2, (1,1,0)/sqrt2; two members each (paper Eq. members).
MODES = [(np.eye(3), -np.eye(3)), (R_PLUS, -R_PLUS), (R_MINUS, -R_MINUS)]
AXES = np.array([R[0] @ [0.0, 0.0, 1.0] for R in MODES])
OUT_CSV = ROOT / "results/data/20261209_closed_form_coverage.csv"
OUT_TXT = ROOT / "results/data/20261209_closed_form_coverage_summary.txt"


def fibonacci_sphere(count):
    """Input count; return (count,3) unit directions [1] (same generator as paper_figures/common.py)."""
    i = np.arange(count, dtype=float)
    z = 1.0 - 2.0 * (i + 0.5) / count
    az = np.pi * (3.0 - np.sqrt(5.0)) * i
    t = np.sqrt(1.0 - z * z)
    return np.column_stack((t * np.cos(az), t * np.sin(az), z))


def own_frame(d):
    """Input unit d (3,) in a member's frame; return (lambda^2 [1], theta [rad]) after the reflection Sigma."""
    if d[2] < 0:
        d = d * np.array([1.0, -1.0, -1.0])
    rd2 = d[0] ** 2 + d[1] ** 2
    return (np.inf if rd2 == 0 else d[2] ** 2 / rd2), np.arctan2(d[1], d[0])


def member_row(d_member):
    """Input d in a member's own frame; return dict with reach [h0], event, lambda^2, theta, sin4theta, sufficient flag."""
    r, kind, _ = wlib.reach(d_member)
    lam2, th = own_frame(d_member)
    suff = bool(lam2 > S ** 2 * wlib.M_closed(th))           # lateral-face sufficient condition (paper Eq. wall)
    return {"r": r, "event": kind, "lam2": lam2, "theta": th, "sin4": np.sin(4 * th), "suff": suff}


def t_top_of(d_member):
    """Input d in a member's frame; return closed-form t_top [h0] (paper Eq. ttop), same for both members."""
    d = d_member * np.array([1.0, -1.0, -1.0]) if d_member[2] < 0 else d_member
    return float(wlib.t_top(d))


def frac(mask):
    """Input boolean array; return percentage [%]."""
    return 100.0 * np.count_nonzero(mask) / mask.size


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_COUNT
    print("== Closed-form coverage check (2026-12-09)")
    print(f"beta* = {BETA_STAR_DEG:.4f} deg, h0 = 1, directions: {count} Fibonacci points on S^2")
    print(f"cone condition lambda^2 >= {CONE_LAMBDA2} (half-angle {CONE_HALF_ANGLE_DEG:.2f} deg about the mode axis)")
    print("mode rule: nearest dominant axis; members of the mode: S and -S; reach by verified wlib.reach")

    dirs = fibonacci_sphere(count)
    rows = []
    for n, d in enumerate(dirs):
        proj = np.abs(AXES @ d)
        near = int(np.argmax(proj))
        mem = [member_row(S_k.T @ d) for S_k in MODES[near]]
        ttop = t_top_of(MODES[near][0].T @ d)
        s_idx = 0 if mem[0]["sin4"] <= 0 else 1                 # member with sin 4theta <= 0
        ms, mo = mem[s_idx], mem[1 - s_idx]
        r6 = max(wlib.reach(S_k.T @ d)[0] for pair in MODES for S_k in pair)
        rows.append({
            "dx": d[0], "dy": d[1], "dz": d[2], "near_axis": near, "lam2": ms["lam2"],
            "fixed_mode_cone": own_frame(d)[0] >= CONE_LAMBDA2,
            "t_top": ttop, "r_s": ms["r"], "event_s": ms["event"], "suff_s": ms["suff"],
            "r_o": mo["r"], "event_o": mo["event"], "suff_o": mo["suff"],
            "r_best": max(ms["r"], mo["r"]), "r_six": r6,
        })
        if (n + 1) % 5000 == 0:
            print(f"  {n + 1}/{count} directions done")

    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    g = lambda k: np.array([r[k] for r in rows])
    lam2, ttop, rs, ro, rb, r6 = g("lam2"), g("t_top"), g("r_s"), g("r_o"), g("r_best"), g("r_six")
    es, eo = g("event_s"), g("event_o")
    ratio = rb / ttop
    cell = (g("near_axis") == 0) & (g("dz") > 0)              # paper's sample: dominant-axis cell of {I,-I}, d_z > 0
    lines = [
        f"directions: {count} (paper cell subset: {np.count_nonzero(cell)})",
        "",
        "[1] cone condition",
        f"  one fixed mode {{I,-I}}: {frac(g('fixed_mode_cone')):.2f}% of the sphere (analytic 1 - 1/sqrt3 = {100 * (1 - 1 / np.sqrt(3)):.2f}%)",
        f"  nearest-axis mode: {frac(lam2 >= CONE_LAMBDA2 - 1e-12):.2f}% (min lambda^2 = {lam2.min():.4f})",
        "",
        "[2] closed form exact: member with sin4theta <= 0 ends at the top face (r_s = t_top)",
        f"  whole sphere: {frac(es == 'top'):.2f}%   sufficient condition lambda^2 > s^2 M(theta_s): {frac(g('suff_s')):.2f}%",
        f"  paper cell  : {frac(es[cell] == 'top'):.2f}%   sufficient: {frac(g('suff_s')[cell]):.2f}% (paper: 98.41%)",
        "",
        "[3] t_top as a lower bound",
        f"  r_o >= t_top : sphere {frac(ro >= ttop * (1 - 1e-12)):.2f}%, cell {frac(ro[cell] >= ttop[cell] * (1 - 1e-12)):.2f}% (paper: 99.10%)",
        f"  max(r_s, r_o) >= t_top : sphere {frac(rb >= ttop * (1 - 1e-12)):.2f}%",
        f"  sufficient for r_o (lambda^2 > s^2 M(theta_o)): sphere {frac(g('suff_o')):.2f}%, cell {frac(g('suff_o')[cell]):.2f}% (paper: 98.50%)",
        "",
        "[4] shortfall of the better member below t_top (r_best / t_top)",
        f"  min = {ratio.min():.4f} at d = {np.round(dirs[np.argmin(ratio)], 4).tolist()}",
    ]
    lines += [f"  directions with r_best/t_top < {lv}: {frac(ratio < lv):.2f}%" for lv in RATIO_LEVELS]
    lines += [
        "",
        "[5] conservatism of t_top where it is a lower bound (r_best / t_top >= 1)",
        f"  median {np.median(ratio[ratio >= 1]):.5f}, p90 {np.percentile(ratio[ratio >= 1], 90):.5f}, max {ratio.max():.4f}",
        f"  best of all six members vs nearest mode: max r_six/r_best = {np.max(r6 / rb):.6f}, directions with r_six > 1.001 r_best: {frac(r6 > 1.001 * rb):.2f}%",
        "",
        "[6] first termination event of the better member",
    ]
    be = np.where(rs >= ro, es, eo)
    lines += [f"  {k}: {frac(be == k):.2f}%" for k in sorted(set(be))]
    lines += ["", f"t_top range over the sphere: {ttop.min():.4f} to {ttop.max():.4f} h0; r_best range {rb.min():.4f} to {rb.max():.4f} h0"]
    text = "\n".join(lines)
    print("\n== Summary\n" + text)
    OUT_TXT.write_text(text + "\n")
    print(f"\nsaved {OUT_CSV.relative_to(ROOT)} and {OUT_TXT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
