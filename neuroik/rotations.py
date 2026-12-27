"""Rotation utilities (vectorised, batch dimension first)."""
from __future__ import annotations

import numpy as np


def rot_to_rpy(R):
    """Roll-pitch-yaw (R = Rz(yaw) Ry(pitch) Rx(roll)), returns (N, 3) [roll, pitch, yaw]."""
    R = np.asarray(R)
    pitch = np.arctan2(-R[..., 2, 0], np.hypot(R[..., 0, 0], R[..., 1, 0]))
    roll = np.arctan2(R[..., 2, 1], R[..., 2, 2])
    yaw = np.arctan2(R[..., 1, 0], R[..., 0, 0])
    return np.stack([roll, pitch, yaw], axis=-1)


def rpy_to_rot(rpy):
    rpy = np.asarray(rpy, dtype=float)
    r, p, y = rpy[..., 0], rpy[..., 1], rpy[..., 2]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    R = np.empty(rpy.shape[:-1] + (3, 3))
    R[..., 0, 0] = cy * cp
    R[..., 0, 1] = cy * sp * sr - sy * cr
    R[..., 0, 2] = cy * sp * cr + sy * sr
    R[..., 1, 0] = sy * cp
    R[..., 1, 1] = sy * sp * sr + cy * cr
    R[..., 1, 2] = sy * sp * cr - cy * sr
    R[..., 2, 0] = -sp
    R[..., 2, 1] = cp * sr
    R[..., 2, 2] = cp * cr
    return R


def rot_to_6d(R):
    """Continuous 6D representation (Zhou et al., CVPR 2019): first two columns."""
    R = np.asarray(R)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def rot_angle_between(R1, R2):
    """Geodesic angle (rad) between rotation matrices, shape (N,)."""
    Rrel = np.swapaxes(R1, -1, -2) @ R2
    tr = np.trace(Rrel, axis1=-2, axis2=-1)
    return np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))


def rot_log(R):
    """Axis-angle vector (so(3) log) of R, shape (N, 3). Robust near 0 and pi."""
    R = np.asarray(R)
    single = R.ndim == 2
    if single:
        R = R[None]
    ang = np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1))
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], axis=1)
    out = np.zeros((R.shape[0], 3))
    small = ang < 1e-6
    near_pi = ang > np.pi - 1e-4
    reg = ~small & ~near_pi
    out[small] = 0.5 * v[small]
    out[reg] = (ang[reg] / (2 * np.sin(ang[reg])))[:, None] * v[reg]
    for k in np.where(near_pi)[0]:
        B = (R[k] + np.eye(3)) / 2
        axis = np.sqrt(np.clip(np.diag(B), 0, None))
        i = int(np.argmax(axis))
        axis = B[:, i] / np.sqrt(B[i, i])
        out[k] = ang[k] * axis
    return out[0] if single else out


def pose_error(T_des, T):
    """6D error [dp; dtheta] taking T to T_des, rotation error expressed in base frame."""
    dp = T_des[..., :3, 3] - T[..., :3, 3]
    Rerr = T_des[..., :3, :3] @ np.swapaxes(T[..., :3, :3], -1, -2)
    return np.concatenate([dp, rot_log(Rerr)], axis=-1)
