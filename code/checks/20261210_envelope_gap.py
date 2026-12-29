"""Loss of the slew-rate map relative to the full momentum envelope (beta*, h0 = 1).

Question (2026-12-10): along each momentum direction d, how far is the constrained
law's exact reach r_best(d) (nearest-axis mode, verified wlib.reach) from the radial extent r_env(d)
of the pyramid's reachable momentum set? A steering law that uses the whole envelope (e.g. GSR) can
at most reach r_env(d), so 1 - r_best/r_env is an upper bound of its momentum (= slew-rate) advantage.

Inputs : number of Fibonacci directions and of slew axes (command line, defaults below).
Outputs: results/data/20261210_envelope_gap.csv, results/data/20261210_envelope_gap_summary.txt.
Units  : momentum in h0; inertia in kg m^2 (only ratios are used, so h0 drops out).

Assumptions
- beta = beta* exactly; gimbal axes (+-s, 0, c), (0, +-s, c) as in code/cmg_pyramid.py.
- The reachable set of the four rotors is filled up to its outer boundary (no interior holes), so
  r_env(d) = max{t : t d = H(delta)}. Its convex hull has support function sum_i ||P_i u||
  (P_i: projection normal to gimbal axis i); where the hull's support point lies on the ray it is
  reachable and r_env equals the hull's radial extent, otherwise (dimples) multi-start SLSQP is used.
- Slew axes map to d = -J u / ||J u|| with the pyramid z axis along body z (assumed for Wie's J).
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
cov = __import__("20261209_closed_form_coverage")

C, S = np.sqrt(1.0 / 3.0), np.sqrt(2.0 / 3.0)        # cos, sin of beta*
GIMBAL_AXES = np.array([[S, 0.0, C], [0.0, S, C], [-S, 0.0, C], [0.0, -S, C]])
J0 = np.array([[1800.0, -50.0, -15.0], [-50.0, 2050.0, 32.0], [-15.0, 32.0, 1840.0]])  # paper, kg m^2
J_WIE = np.diag([21400.0, 20100.0, 5000.0])          # Wie, Bailey, Heiberg 2001 (diagonal), kg m^2
TTOP_FACTOR = 0.975                                  # sampled worst r_best / t_top (2026-12-09)
DEFAULT_DIRS, DEFAULT_AXES = 5000, 2000
ON_RAY_TOL = 1e-7                                    # |H_support - rho d| [h0] to accept the hull point
FEAS_TOL = 1e-9                                      # SLSQP equality residual [h0]
N_STARTS = 12                                        # SLSQP starts in dimple directions
RNG = np.random.default_rng(20261210)
OUT_CSV = cov.ROOT / "results/data/20261210_envelope_gap.csv"
OUT_TXT = cov.ROOT / "results/data/20261210_envelope_gap_summary.txt"


def momentum(delta):
    """Input gimbal angles (4,) [rad]; return total momentum (3,) [h0] (code/cmg_pyramid.py, exact beta*)."""
    s, c = np.sin(delta), np.cos(delta)
    return np.array([-C * s[0] - c[1] + C * s[2] + c[3],
                     c[0] - C * s[1] - c[2] + C * s[3],
                     S * np.sum(s)])


def support_point(u):
    """Input normal u (3,); return the envelope point sum_i P_i u / ||P_i u|| [h0] and min ||P_i u||."""
    p = u[None, :] - (GIMBAL_AXES @ u)[:, None] * GIMBAL_AXES
    n = np.linalg.norm(p, axis=1)
    return (p / n[:, None]).sum(axis=0), n.min()


def hull_radius(d):
    """Input unit d; return (radial extent of the convex hull [h0], optimal normal u*)."""
    e1 = np.cross(d, [1.0, 0.0, 0.0] if abs(d[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    f = lambda ab: sum(np.linalg.norm(u - (g @ u) * g) for g in GIMBAL_AXES for u in [d + ab[0] * e1 + ab[1] * e2])
    res = minimize(f, np.zeros(2), method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 4000})
    return res.fun, d + res.x[0] * e1 + res.x[1] * e2


def reach_slsqp(d, starts):
    """Input unit d and start configurations; return max t [h0] with H(delta) = t d over the starts."""
    best = 0.0
    for d0 in starts:
        cons = {"type": "eq", "fun": lambda z: momentum(z[:4]) - z[4] * d}
        res = minimize(lambda z: -z[4], np.append(d0, max(momentum(d0) @ d, 0.0)), method="SLSQP",
                       constraints=[cons], options={"ftol": 1e-13, "maxiter": 500})
        if np.linalg.norm(momentum(res.x[:4]) - res.x[4] * d) < FEAS_TOL:
            best = max(best, res.x[4])
    return best


def delta_from_support(u):
    """Input normal u; return gimbal angles (4,) [rad] whose rotor momenta are the support directions."""
    h = u[None, :] - (GIMBAL_AXES @ u)[:, None] * GIMBAL_AXES
    h /= np.linalg.norm(h, axis=1)[:, None]
    # rotor i: h_i = cos(delta) a_i + sin(delta) b_i (read from momentum())
    a = np.array([[0, 1, 0], [-1, 0, 0], [0, -1, 0], [1, 0, 0]], float)
    b = np.array([[-C, 0, S], [0, -C, S], [C, 0, S], [0, C, S]])
    return np.arctan2(np.sum(h * b, axis=1), np.sum(h * a, axis=1))


def envelope_reach(d):
    """Input unit d; return (r_env [h0], hull radius [h0], 'hull' or 'dimple')."""
    rho, u = hull_radius(d)
    point, nmin = support_point(u)
    if nmin > 1e-6 and np.linalg.norm(point - rho * d) < ON_RAY_TOL:
        return rho, rho, "hull"
    starts = [delta_from_support(u)] + list(RNG.uniform(-np.pi, np.pi, (N_STARTS - 1, 4)))
    return reach_slsqp(d, starts), rho, "dimple"


def r_best_and_ttop(d):
    """Input unit d; return (exact reach of the nearest-axis mode [h0], closed-form t_top [h0])."""
    near = int(np.argmax(np.abs(cov.AXES @ d)))
    r = max(cov.wlib.reach(S_k.T @ d)[0] for S_k in cov.MODES[near])
    return r, cov.t_top_of(cov.MODES[near][0].T @ d)


def frame_check(n=200):
    """Check that the momentum model and wlib share a frame: top-face points (phi = pi/2) satisfy |H| = t_top(H/|H|)."""
    err = 0.0
    for psi, gam in RNG.uniform(-np.pi / 2, np.pi / 2, (n, 2)):
        delta = np.array([[1, 1, 0], [1, 0, 1], [1, -1, 0], [1, 0, -1]], float) @ [np.pi / 2, psi, gam]
        H = momentum(delta)
        err = max(err, abs(np.linalg.norm(H) - cov.t_top_of(H / np.linalg.norm(H))))
    return err


def stats(x):
    """Input ratios; return 'min / p10 / median' string."""
    return f"min {x.min():.4f}, p10 {np.percentile(x, 10):.4f}, median {np.median(x):.4f}"


def main():
    n_dirs = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIRS
    n_axes = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_AXES
    print(f"== Envelope gap: beta* = {cov.BETA_STAR_DEG:.4f} deg, h0 = 1, {n_dirs} directions, {n_axes} slew axes")
    print(f"frame check (top face |H| vs wlib t_top): max error {frame_check():.2e} h0")
    z = np.array([0.0, 0.0, 1.0])
    print(f"axis check: r_env(z) = {envelope_reach(z)[0]:.6f} (analytic 4s = {4 * S:.6f}), "
          f"r_env((1,1,0)/sqrt2) = {envelope_reach(np.array([1, 1, 0]) / np.sqrt(2))[0]:.6f}")

    rows = []
    dirs = cov.fibonacci_sphere(n_dirs)
    for k, d in enumerate(dirs):
        r_env, rho, kind = envelope_reach(d)
        r_b, tt = r_best_and_ttop(d)
        rows.append({"dx": d[0], "dy": d[1], "dz": d[2], "r_env": r_env, "r_hull": rho, "kind": kind,
                     "r_best": r_b, "t_top": tt})
        if (k + 1) % 1000 == 0:
            print(f"  {k + 1}/{n_dirs}")
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    g = lambda key: np.array([r[key] for r in rows])
    r_env, r_b, tt, kind = g("r_env"), g("r_best"), g("t_top"), g("kind")
    ratio, ratio_cf = r_b / r_env, TTOP_FACTOR * tt / r_env
    uniform = r_b.min()
    lines = [
        f"sanity: r_best > r_env in {np.count_nonzero(r_b > r_env * (1 + 1e-9))} directions (must be 0); "
        f"dimple directions {np.count_nonzero(kind == 'dimple')}; r_env range {r_env.min():.4f}-{r_env.max():.4f} h0",
        "",
        "[1] over momentum directions d (uniform on the sphere)",
        f"  exact map  r_best / r_env : {stats(ratio)}",
        f"  closed form 0.975 t_top / r_env : {stats(ratio_cf)}",
        f"  uniform limit min(r_best) / r_env : {stats(uniform / r_env)}",
    ]
    for name, J in (("paper J0", J0), ("Wie 2001 J (diagonal)", J_WIE)):
        ra, rc, ru = [], [], []
        for u in cov.fibonacci_sphere(n_axes):
            Ju = J @ u
            dd = -Ju / np.linalg.norm(Ju)
            re = envelope_reach(dd)[0]
            rb, t = r_best_and_ttop(dd)
            ra.append(rb / re), rc.append(TTOP_FACTOR * t / re), ru.append(re)
        ra, rc = np.array(ra), np.array(rc)
        lines += ["", f"[2] over slew axes u, {name} (rate-limit ratio = momentum ratio along d = -Ju/|Ju|)",
                  f"  exact map / envelope : {stats(ra)}",
                  f"  closed-form map / envelope : {stats(rc)}"]
    text = "\n".join(lines)
    print("\n== Summary\n" + text)
    OUT_TXT.write_text(text + "\n")
    print(f"saved {OUT_CSV.relative_to(cov.ROOT)}, {OUT_TXT.relative_to(cov.ROOT)}")


if __name__ == "__main__":
    main()
