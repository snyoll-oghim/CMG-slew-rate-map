"""Closed-form radial reach of the constrained steering law, evaluated with root finding (brentq). beta* exact. Units: rad, h0."""
import numpy as np
from scipy.optimize import brentq

C2, S2 = 1.0 / 3.0, 2.0 / 3.0
C, S = np.sqrt(C2), np.sqrt(S2)
N_SCAN = 4001
# scan grid on (0, pi/2), refined towards both ends
_u = np.linspace(0.0, 1.0, N_SCAN + 2)[1:-1]
PHI_SCAN = np.pi / 2 * (0.5 - 0.5 * np.cos(np.pi * _u))


def parts(phi, lam, th):
    """Return (t*r_d, E, wall margin k^2 - |cos 2alpha|, U, V) at phi (array ok) for (lam, theta)."""
    q = S2 * np.sin(phi) ** 2
    rho2 = C2 + q
    al = th - np.pi - np.arctan2(np.sin(phi), C * np.cos(phi))
    k2 = lam * lam * rho2 / q
    tau = np.sqrt(4 * k2 / ((k2 + 1) ** 2 - np.sin(2 * al) ** 2))
    E = (lam**4 * rho2**3 + 2 * lam**2 * rho2 * q**2 + q**2 * (q - C2) * np.cos(2 * al) ** 2
         - C * q**2.5 * np.sin(4 * al) / (S * np.cos(phi)))
    return 2 * np.sqrt(rho2) * tau, E, k2 - np.abs(np.cos(2 * al)), tau * np.cos(al), tau * np.sin(al)


def reach(d):
    """Radial reach r(d) [h0] of the +I system in its own frame, d (3,) unit, any d_z.
    Returns (r, kind, phi_c [rad]); kind in {'top', 'wall', 'fold', 'plane', 'axis'}."""
    d = np.asarray(d, float)
    if d[2] < 0:
        d = d * np.array([1.0, -1.0, -1.0])
    rd = np.hypot(d[0], d[1])
    if d[2] == 0.0:
        return 2 * C / max(abs(d[0]), abs(d[1])), "plane", 0.0
    if rd < 1e-14:
        return 4 * S / d[2], "axis", np.pi / 2
    lam, th = d[2] / rd, np.arctan2(d[1], d[0])
    _, E, W, _, _ = parts(PHI_SCAN, lam, th)
    bad = np.flatnonzero((E <= 0) | (W <= 0))
    if not len(bad):
        return t_top(d), "top", np.pi / 2
    i = bad[0]
    lo = PHI_SCAN[i - 1] if i > 0 else 1e-12
    hi = PHI_SCAN[i]
    roots = []
    for idx, kind in ((1, "fold"), (2, "wall")):
        f = lambda p: parts(p, lam, th)[idx]
        if f(hi) <= 0 < f(lo):
            roots.append((brentq(f, lo, hi, xtol=1e-15), kind))
    if not roots:                       # failure already at the first scan point (lam -> 0)
        return parts(lo, lam, th)[0] / rd, "wall", lo
    p, kind = min(roots)
    return parts(p, lam, th)[0] / rd, kind, p


def t_top(d):
    """Closed form of Theorem R(c): 4 s d_z / sqrt((d_z^2 + s^2 r_d^2)^2 - 4 s^4 d_x^2 d_y^2) [h0]."""
    r2 = d[0] ** 2 + d[1] ** 2
    return 4 * S * d[2] / np.sqrt((d[2] ** 2 + S2 * r2) ** 2 - 4 * S2 * S2 * d[0] ** 2 * d[1] ** 2)


def M_closed(theta):
    """M(theta) = max_{a in [0, pi/2]} sin^2 a |cos(2 theta - 2a)| from the critical-point candidates."""
    cands = [np.pi]
    for n in range(-6, 7):
        b = (4 * theta - np.pi) / 3 + 2 * np.pi * n / 3
        if 0 <= b <= np.pi:
            cands.append(b)
    return max(abs(0.5 * (1 - np.cos(b)) * np.cos(2 * theta - b)) for b in cands)


def category(d):
    """Classify a direction in a system's own frame: 'C', 'wall' (right twist, lam^2 >= 1/2, lam^2 <= s^2 M),
    'twist' (sin 4theta > 0, lam^2 >= 1/2), 'low' (lam^2 < 1/2, right twist), 'low+twist'."""
    d = np.asarray(d, float)
    if d[2] < 0:
        d = d * np.array([1.0, -1.0, -1.0])
    r2 = d[0] ** 2 + d[1] ** 2
    if r2 < 1e-28:
        return "C"
    lam2, th = d[2] ** 2 / r2, np.arctan2(d[1], d[0])
    right = np.sin(4 * th) <= 0
    if lam2 < 0.5:
        return "low" if right else "low+twist"
    if not right:
        return "twist"
    return "C" if lam2 > S2 * M_closed(th) else "wall"
