"""Numerical inverse kinematics: damped least squares (Levenberg-Marquardt style).

dq = J^T (J J^T + lambda^2 I)^-1 e, with e = [dp; log(R_des R^T)] in the base
frame and lambda adapted per row (see ik_dls). Joint limits are enforced by clamping after every step. Vectorised over a batch:
each row iterates until it converges, then it is frozen.
"""
from __future__ import annotations

import numpy as np

from . import puma560 as P
from .rotations import pose_error


def ik_dls(T_des, q0, max_iter=200, tol_pos=1e-6, tol_rot=1e-6, damping=0.01,
           step_max=0.5, clamp_limits=True, adaptive=True):
    """Solve IK from initial guess(es) q0.

    adaptive=True uses the Levenberg-Marquardt accept/reject rule: a step that
    lowers the squared error is accepted and lambda is halved; otherwise it is
    rejected and lambda is quadrupled. adaptive=False is plain fixed-damping DLS.

    T_des: (N,4,4); q0: (N,6) or (6,). Returns dict with q, converged mask,
    iterations used per row, final position error (m) and rotation error (rad).
    """
    T_des = np.asarray(T_des, dtype=float)
    if T_des.ndim == 2:
        T_des = T_des[None]
    n = T_des.shape[0]
    q = np.broadcast_to(np.asarray(q0, dtype=float), (n, 6)).copy()
    if clamp_limits:
        q = np.clip(q, P.QLIM[:, 0], P.QLIM[:, 1])
    lam = np.full(n, float(damping))
    active = np.ones(n, dtype=bool)
    iters = np.zeros(n, dtype=int)
    eye6 = np.eye(6)
    e_all = pose_error(T_des, P.fk(q))
    for it in range(max_iter):
        ep = np.linalg.norm(e_all[:, :3], axis=1)
        er = np.linalg.norm(e_all[:, 3:], axis=1)
        active &= ~((ep < tol_pos) & (er < tol_rot))
        idx = np.where(active)[0]
        if idx.size == 0:
            break
        e = e_all[idx]
        J = P.jacobian(q[idx])
        JJt = J @ np.swapaxes(J, 1, 2) + (lam[idx] ** 2)[:, None, None] * eye6
        dq = np.einsum('nji,nj->ni', J, np.linalg.solve(JJt, e[..., None])[..., 0])
        nrm = np.linalg.norm(dq, axis=1, keepdims=True)
        dq *= np.minimum(1.0, step_max / np.maximum(nrm, 1e-12))
        q_new = q[idx] + dq
        if clamp_limits:
            q_new = np.clip(q_new, P.QLIM[:, 0], P.QLIM[:, 1])
        e_new = pose_error(T_des[idx], P.fk(q_new))
        iters[idx] += 1
        if adaptive:
            better = np.sum(e_new ** 2, 1) < np.sum(e ** 2, 1)
            acc = idx[better]
            q[acc], e_all[acc] = q_new[better], e_new[better]
            lam[acc] = np.maximum(lam[acc] * 0.5, 1e-6)
            rej = idx[~better]
            lam[rej] = np.minimum(lam[rej] * 4.0, 1e3)
        else:
            q[idx], e_all[idx] = q_new, e_new
    ep = np.linalg.norm(e_all[:, :3], axis=1)
    er = np.linalg.norm(e_all[:, 3:], axis=1)
    conv = (ep < tol_pos * 10) & (er < tol_rot * 10)
    return {"q": q, "converged": conv, "iters": iters, "pos_err": ep, "rot_err": er}
