"""Cartesian trajectory generation (position + orientation) and IK tracking helpers."""
from __future__ import annotations

import numpy as np

from .rotations import rot_log


def _exp_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def quintic_s(n):
    """Minimum-jerk time scaling s(t) in [0,1] with zero vel/acc at the ends."""
    t = np.linspace(0, 1, n)
    return 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5


def straight_line(T0, T1, n):
    """Straight-line position + geodesic (slerp) orientation, quintic timing."""
    s = quintic_s(n)
    w = rot_log(T0[:3, :3].T @ T1[:3, :3])
    T = np.zeros((n, 4, 4))
    for i, si in enumerate(s):
        T[i, :3, :3] = T0[:3, :3] @ _exp_so3(si * w)
        T[i, :3, 3] = (1 - si) * T0[:3, 3] + si * T1[:3, 3]
        T[i, 3, 3] = 1
    return T


def circle(center, radius, R_fixed, n, normal=(0, 0, 1)):
    """Circle in the plane with the given normal, constant orientation."""
    nrm = np.asarray(normal, float) / np.linalg.norm(normal)
    u = np.cross(nrm, [1, 0, 0] if abs(nrm[0]) < 0.9 else [0, 1, 0]); u /= np.linalg.norm(u)
    v = np.cross(nrm, u)
    th = np.linspace(0, 2 * np.pi, n)
    T = np.zeros((n, 4, 4))
    T[:, :3, :3] = R_fixed
    T[:, :3, 3] = center + radius * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v)
    T[:, 3, 3] = 1
    return T


def figure_eight(center, a, R0, n, tilt_deg=15.0):
    """Lemniscate of Gerono in the y-z plane with a sinusoidally varying tool orientation."""
    th = np.linspace(0, 2 * np.pi, n)
    T = np.zeros((n, 4, 4))
    for i, t in enumerate(th):
        T[i, :3, 3] = center + np.array([0.0, a * np.sin(t), a * np.sin(t) * np.cos(t)])
        T[i, :3, :3] = R0 @ _exp_so3(np.deg2rad(tilt_deg) * np.sin(t) * np.array([1.0, 0, 0]))
        T[i, 3, 3] = 1
    return T
