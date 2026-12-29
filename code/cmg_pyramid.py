"""Normalized Wie-convention kinematics for the four-CMG pyramid.

Assumptions: unit rotor momentum, no body rotation, and instantaneous gimbal
rate tracking. Angles are radians; momentum is in units of one rotor's h0.
"""

import numpy as np

BETA_DEG = 54.73
BETA_RAD = np.deg2rad(BETA_DEG)
C = np.cos(BETA_RAD)
S = np.sin(BETA_RAD)
H0 = 1.0
GIMBAL_RATE_MAX = 1.0
SINGULAR_TOL = 1e-9
BOUNDARY_EIGENVALUE_TOL = 1e-12
ZETA_BOUNDARY_RAD = np.arctan(C)


def wrap(x):
    """Map input angle(s) x [rad] to an array in (-pi, pi] [rad]."""
    value = np.remainder(np.asarray(x, dtype=float) + np.pi, 2.0 * np.pi) - np.pi
    return np.where(value <= -np.pi, np.pi, value)


def momenta(delta):
    """Return individual momenta (..., 3, 4) [h0] for delta (..., 4) [rad]."""
    delta = np.asarray(delta, dtype=float)
    sin_delta, cos_delta = np.sin(delta), np.cos(delta)
    return H0 * np.stack(
        (
            np.stack((-C * sin_delta[..., 0], -cos_delta[..., 1],
                      C * sin_delta[..., 2], cos_delta[..., 3]), axis=-1),
            np.stack((cos_delta[..., 0], -C * sin_delta[..., 1],
                      -cos_delta[..., 2], C * sin_delta[..., 3]), axis=-1),
            S * sin_delta,
        ), axis=-2,
    )


def H(delta):
    """Return total momentum (..., 3) [h0] for delta (..., 4) [rad]."""
    return np.sum(momenta(delta), axis=-1)


def jacobian(delta):
    """Return dH/ddelta (..., 3, 4) [h0/rad] for delta (..., 4) [rad]."""
    delta = np.asarray(delta, dtype=float)
    sin_delta, cos_delta = np.sin(delta), np.cos(delta)
    return H0 * np.stack(
        (
            np.stack((-C * cos_delta[..., 0], sin_delta[..., 1],
                      C * cos_delta[..., 2], -sin_delta[..., 3]), axis=-1),
            np.stack((-sin_delta[..., 0], -C * cos_delta[..., 1],
                      sin_delta[..., 2], C * cos_delta[..., 3]), axis=-1),
            S * cos_delta,
        ), axis=-2,
    )


def singular_values(delta):
    """Return descending singular values (..., 3) [h0/rad] at delta [rad]."""
    return np.linalg.svd(jacobian(delta), compute_uv=False)


def classify(delta):
    """Classify one delta (4,) [rad]; return singular flag, kind and det_Q.

    The dictionary also contains rank, u (3,), N (4, 2), Q (2, 2), and its
    eigenvalues at a rank-two singularity. u and N are dimensionless; Q has
    units h0 and det_Q has units h0**2. Regular states have det_Q = NaN.
    Classification uses the sign of det_Q without changing the specified
    sign test; near_boundary separately flags roundoff-sized eigenvalues.
    """
    left, values, right = np.linalg.svd(jacobian(delta), full_matrices=True)
    rank = int(np.count_nonzero(values >= SINGULAR_TOL))
    result = {
        "is_singular": bool(values[-1] < SINGULAR_TOL), "rank": rank,
        "kind": "regular", "det_Q": float("nan"), "near_boundary": False,
        "u": left[:, -1], "N": right[-2:, :].T,
    }
    if rank == 2:
        projection = result["u"] @ momenta(delta)
        Q = result["N"].T @ (projection[:, None] * result["N"])
        eigenvalues = np.linalg.eigvalsh(Q)
        determinant = float(np.linalg.det(Q))
        result.update({
            "Q": Q, "eigenvalues": eigenvalues, "det_Q": determinant,
            "kind": ("elliptic" if determinant > 0.0 else
                     "hyperbolic" if determinant < 0.0 else "degenerate"),
            "near_boundary": bool(np.min(np.abs(eigenvalues)) <=
                                  BOUNDARY_EIGENVALUE_TOL),
        })
    elif rank < 2:
        result["kind"] = "higher_order_singular"
    return result


def outward_direction(delta):
    """Return unit left-null direction (3,) [1] with u.H(delta)>0; delta [rad]."""
    u = classify(delta)["u"].copy()
    if np.dot(u, H(delta)) < 0.0:
        u *= -1.0
    return u
