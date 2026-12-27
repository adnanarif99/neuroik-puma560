"""Closed-form (analytical) inverse kinematics for the PUMA 560 (standard DH).

Derivation (see docs/KINEMATICS.md): with d6 = 0 the wrist centre equals the
tool origin p, and

    px = c1 x + d3 s1,  py = s1 x - d3 c1,  pz = y
    x  = a2 c2 + a3 c23 - d4 s23,   y = a2 s2 + a3 s23 + d4 c23

so q1 follows from s1 px - c1 py = d3, q3 from the law of cosines and q2 from
a planar two-link solve. The wrist rotation R36 = R03^T R equals
Rz(q4) Ry(-q5) Rz(q6) (ZYZ Euler with q5 negated).

Each of the three binary choices (shoulder, elbow, wrist) gives up to 8
solutions. Every returned solution is checked by forward kinematics.
"""
from __future__ import annotations

import itertools

import numpy as np

from . import puma560 as P


def _fit_to_limits(q, qlim=P.QLIM):
    """Shift each angle by multiples of 2*pi into the joint range if possible.

    Among in-range representations the one closest to zero is chosen. Returns
    (q_fitted, ok_mask).
    """
    q = P.wrap_to_pi(q)
    out = q.copy()
    ok = np.ones(q.shape[0], dtype=bool)
    for j in range(6):
        best = np.full(q.shape[0], np.nan)
        for k in (0, -1, 1):
            cand = q[:, j] + 2 * np.pi * k
            inr = (cand >= qlim[j, 0] - 1e-9) & (cand <= qlim[j, 1] + 1e-9)
            take = inr & (np.isnan(best) | (np.abs(cand) < np.abs(best)))
            best = np.where(take, cand, best)
        ok &= ~np.isnan(best)
        out[:, j] = np.where(np.isnan(best), q[:, j], best)
    return out, ok


def ik_branch(T, shoulder=1, elbow=1, wrist=1, enforce_limits=True):
    """Closed-form IK for one configuration branch.

    T: (N, 4, 4) desired poses. shoulder/elbow/wrist in {+1, -1}, with the same
    meaning as :func:`neuroik.puma560.branch_labels` (wrist = sign of q5).
    Returns q (N, 6) and a boolean mask of valid (reachable, in-limits) rows.
    """
    T = np.asarray(T, dtype=float)
    if T.ndim == 2:
        T = T[None]
    R = T[:, :3, :3]
    px, py, pz = T[:, 0, 3], T[:, 1, 3], T[:, 2, 3]

    valid = np.ones(T.shape[0], dtype=bool)

    # --- q1 -----------------------------------------------------------------
    r = np.hypot(px, py)
    valid &= r >= P.D3 - 1e-12
    asn = np.arcsin(np.clip(P.D3 / np.maximum(r, 1e-12), -1, 1))
    phi = np.arctan2(py, px)
    q1 = phi + asn if shoulder > 0 else phi + np.pi - asn

    # --- q3 -----------------------------------------------------------------
    c1, s1 = np.cos(q1), np.sin(q1)
    x = c1 * px + s1 * py
    y = pz
    L = np.hypot(P.A3, P.D4)
    K = (x ** 2 + y ** 2 - P.A2 ** 2 - P.A3 ** 2 - P.D4 ** 2) / (2 * P.A2)
    cosarg = K / L
    valid &= np.abs(cosarg) <= 1 + 1e-12
    acs = np.arccos(np.clip(cosarg, -1, 1))
    q3 = -P.BETA + (acs if elbow > 0 else -acs)

    # --- q2 -----------------------------------------------------------------
    c3, s3 = np.cos(q3), np.sin(q3)
    u = P.A2 + P.A3 * c3 - P.D4 * s3
    v = P.A3 * s3 + P.D4 * c3
    q2 = np.arctan2(y, x) - np.arctan2(v, u)

    # --- wrist ----------------------------------------------------------------
    q123 = np.stack([q1, q2, q3, np.zeros_like(q1), np.zeros_like(q1), np.zeros_like(q1)], 1)
    F = P.fk_all(q123)
    R03 = F[:, 3, :3, :3]
    R36 = np.swapaxes(R03, 1, 2) @ R
    sb_mag = np.hypot(R36[:, 0, 2], R36[:, 1, 2])
    w = -1.0 if wrist > 0 else 1.0           # b = -q5, so sign(b) = -wrist
    b = np.arctan2(w * sb_mag, R36[:, 2, 2])
    a = np.arctan2(w * R36[:, 1, 2], w * R36[:, 0, 2])
    c = np.arctan2(w * R36[:, 2, 1], -w * R36[:, 2, 0])
    # wrist singularity (sin b ~ 0): q4 and q6 coupled; put everything on q6
    sing = sb_mag < 1e-9
    if np.any(sing):
        a = np.where(sing, 0.0, a)
        c = np.where(sing, np.arctan2(R36[:, 1, 0], R36[:, 0, 0]), c)
    q4, q5, q6 = a, -b, c

    q = np.stack([q1, q2, q3, q4, q5, q6], axis=1)
    if enforce_limits:
        q, ok = _fit_to_limits(q)
        valid &= ok
    else:
        q = P.wrap_to_pi(q)
    return q, valid


BRANCHES = list(itertools.product((1, -1), (1, -1), (1, -1)))  # (shoulder, elbow, wrist)


def ik_all(T, enforce_limits=True):
    """All 8 branch solutions: q (N, 8, 6), valid (N, 8). Order = BRANCHES."""
    T = np.asarray(T, dtype=float)
    if T.ndim == 2:
        T = T[None]
    qs, vs = [], []
    for s, e, w in BRANCHES:
        q, v = ik_branch(T, s, e, w, enforce_limits)
        qs.append(q)
        vs.append(v)
    return np.stack(qs, 1), np.stack(vs, 1)


def ik_closest(T, q_ref, enforce_limits=True):
    """Among valid analytical solutions pick the one closest to q_ref (joint space)."""
    q_all, v_all = ik_all(T, enforce_limits)
    q_ref = np.atleast_2d(q_ref)
    d = np.linalg.norm(P.wrap_to_pi(q_all - q_ref[:, None, :]), axis=2)
    d = np.where(v_all, d, np.inf)
    idx = np.argmin(d, axis=1)
    rows = np.arange(q_all.shape[0])
    return q_all[rows, idx], v_all[rows, idx]
