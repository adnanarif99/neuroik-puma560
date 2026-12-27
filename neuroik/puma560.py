"""PUMA 560 kinematic model (standard Denavit-Hartenberg convention).

Geometry: the classic Paul & Zhang / Corke parameter set used by Peter Corke's
Robotics Toolbox ``mdl_puma560`` (standard DH). See Corke & Armstrong-Helouvry,
"A search for consensus among model parameters reported for the PUMA 560
robot", ICRA 1994.

Units: metres and radians everywhere. Joint ordering q = [q1 .. q6], base to
wrist. The tool frame coincides with the wrist centre (d6 = 0), as in Corke's
model, so end-effector position depends only on q1..q3.

All functions are vectorised over a leading batch dimension.
"""
from __future__ import annotations

import numpy as np

# --- DH table: theta_i (joint variable), d_i, a_i, alpha_i ------------------
A2 = 0.4318     # m
A3 = 0.0203     # m
D3 = 0.15005    # m
D4 = 0.4318     # m
D6 = 0.0        # m  (tool at wrist centre)

DH_D = np.array([0.0, 0.0, D3, D4, 0.0, D6])
DH_A = np.array([0.0, A2, A3, 0.0, 0.0, 0.0])
DH_ALPHA = np.array([np.pi / 2, 0.0, -np.pi / 2, np.pi / 2, -np.pi / 2, 0.0])

# Mechanical joint limits (Corke mdl_puma560), radians.
QLIM_DEG = np.array([
    [-160.0, 160.0],
    [-45.0, 225.0],
    [-225.0, 45.0],
    [-110.0, 170.0],
    [-100.0, 100.0],
    [-266.0, 266.0],
])
QLIM = np.deg2rad(QLIM_DEG)

# Named configurations (Corke): zero, "ready" (arm straight up), nominal.
QZ = np.zeros(6)
QR = np.array([0.0, np.pi / 2, -np.pi / 2, 0.0, 0.0, 0.0])
QN = np.array([0.0, np.pi / 4, -np.pi, 0.0, np.pi / 4, 0.0])

N_JOINTS = 6


def dh_transform(theta, d, a, alpha):
    """Standard DH link transform A = Rz(theta) Tz(d) Tx(a) Rx(alpha).

    ``theta`` may be an array of shape (N,); d, a, alpha are scalars.
    Returns (N, 4, 4).
    """
    theta = np.asarray(theta, dtype=float)
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    n = theta.shape[0]
    T = np.zeros((n, 4, 4))
    T[:, 0, 0] = ct
    T[:, 0, 1] = -st * ca
    T[:, 0, 2] = st * sa
    T[:, 0, 3] = a * ct
    T[:, 1, 0] = st
    T[:, 1, 1] = ct * ca
    T[:, 1, 2] = -ct * sa
    T[:, 1, 3] = a * st
    T[:, 2, 1] = sa
    T[:, 2, 2] = ca
    T[:, 2, 3] = d
    T[:, 3, 3] = 1.0
    return T


def _as_batch(q):
    q = np.asarray(q, dtype=float)
    single = q.ndim == 1
    return (q[None, :] if single else q), single


def fk_all(q):
    """Return cumulative frames T_0^i for i = 0..6, shape (N, 7, 4, 4)."""
    q, single = _as_batch(q)
    n = q.shape[0]
    frames = np.zeros((n, 7, 4, 4))
    frames[:, 0] = np.eye(4)
    T = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    for i in range(N_JOINTS):
        T = T @ dh_transform(q[:, i], DH_D[i], DH_A[i], DH_ALPHA[i])
        frames[:, i + 1] = T
    return frames[0] if single else frames


def fk(q):
    """End-effector homogeneous transform T_0^6, shape (N, 4, 4) or (4, 4)."""
    q, single = _as_batch(q)
    T = fk_all(q)[:, -1]
    return T[0] if single else T


def jacobian(q):
    """Geometric Jacobian in the base frame, rows [v; w], shape (N, 6, 6)."""
    q, single = _as_batch(q)
    F = fk_all(q)
    o_n = F[:, -1, :3, 3]
    J = np.zeros((q.shape[0], 6, 6))
    for i in range(N_JOINTS):
        z = F[:, i, :3, 2]
        o = F[:, i, :3, 3]
        J[:, :3, i] = np.cross(z, o_n - o)
        J[:, 3:, i] = z
    return J[0] if single else J


def within_limits(q, qlim=QLIM, tol=1e-9):
    q, single = _as_batch(q)
    ok = np.all((q >= qlim[:, 0] - tol) & (q <= qlim[:, 1] + tol), axis=1)
    return ok[0] if single else ok


def wrap_to_pi(x):
    return (np.asarray(x) + np.pi) % (2 * np.pi) - np.pi


# --- configuration (branch) labels ------------------------------------------
BETA = np.arctan2(D4, A3)  # elbow offset angle


def branch_labels(q):
    """Return integer labels (shoulder, elbow, wrist) in {+1, -1} for q.

    shoulder: sign of the in-plane reach x = c1 px + s1 py (+1 = "right/front").
    elbow:    sign of sin(q3 + beta), i.e. which acos root of the elbow equation.
    wrist:    sign of q5 (wrist flip). q5 == 0 is the wrist singularity.

    These match the three binary choices of :func:`neuroik.ik_analytical.ik_branch`.
    """
    q, single = _as_batch(q)
    q2, q3 = q[:, 1], q[:, 2]
    x = A2 * np.cos(q2) + A3 * np.cos(q2 + q3) - D4 * np.sin(q2 + q3)
    s = np.where(x >= 0, 1, -1)
    e = np.where(np.sin(q3 + BETA) >= 0, 1, -1)
    w = np.where(q[:, 4] >= 0, 1, -1)
    lab = np.stack([s, e, w], axis=1)
    return lab[0] if single else lab
