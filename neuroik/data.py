"""Dataset generation and feature encoding.

Samples are drawn uniformly in joint space within the mechanical limits (q6
restricted to [-pi, pi] so that every joint range spans < 360 deg and the
representation is unique), mapped through forward kinematics, and optionally
filtered to one IK configuration branch (see puma560.branch_labels). Within a
branch the analytical IK has exactly one in-limit solution, so pose -> joints
is a single-valued function that a regression network can learn.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from . import puma560 as P
from .rotations import rot_to_6d, rot_to_rpy

DEFAULT_BRANCH = (1, -1, 1)  # branch that contains Corke's nominal pose qn


def sampling_limits():
    lo, hi = P.QLIM[:, 0].copy(), P.QLIM[:, 1].copy()
    lo[5], hi[5] = -np.pi, np.pi
    return lo, hi


def generate(n, seed, branch=DEFAULT_BRANCH, chunk=200_000):
    """Return dict(q, T) with n samples. branch=None keeps all branches."""
    rng = np.random.default_rng(seed)
    lo, hi = sampling_limits()
    qs = []
    have = 0
    while have < n:
        q = rng.uniform(lo, hi, size=(chunk, 6))
        if branch is not None:
            keep = np.all(P.branch_labels(q) == np.asarray(branch), axis=1)
            q = q[keep]
        qs.append(q)
        have += q.shape[0]
    q = np.concatenate(qs)[:n]
    T = P.fk(q)
    return {"q": q, "T": T}


def pose_features(T, mode):
    """Network input from poses T (N,4,4).

    mode 'xyz_rpy': [x, y, z, roll, pitch, yaw]           (6)
    mode 'xyz_6d' : [x, y, z, r11, r21, r31, r12, r22, r32] (9)
    mode 'xyz_rot': [x, y, z, R flattened row-major]        (12)
    """
    p = T[:, :3, 3]
    R = T[:, :3, :3]
    if mode == "xyz_rpy":
        return np.concatenate([p, rot_to_rpy(R)], 1)
    if mode == "xyz_6d":
        return np.concatenate([p, rot_to_6d(R)], 1)
    if mode == "xyz_rot":
        return np.concatenate([p, R.reshape(-1, 9)], 1)
    raise ValueError(mode)


def joint_targets(q, mode):
    """'angle': q (6); 'sincos': [sin q, cos q] (12)."""
    if mode == "angle":
        return q.copy()
    if mode == "sincos":
        return np.concatenate([np.sin(q), np.cos(q)], 1)
    raise ValueError(mode)


def to_sampling_range(q):
    """Shift angles by +-2*pi into the sampling range (q2 in [-45,225] deg, q3 in [-225,45] deg, ...).

    atan2 returns values in [-pi, pi]; joints whose range is not [-pi, pi] must be
    mapped back, otherwise e.g. q2 = 200 deg decodes to -160 deg (outside the limits).
    The representative (q + 2*pi*k, k in {-1, 0, 1}) closest to the interval [lo, hi] is
    chosen, so a prediction slightly past a limit (q1 = 160.2 deg) stays near it rather
    than jumping by 360 deg.
    """
    lo, hi = sampling_limits()
    q = np.asarray(q, dtype=float)
    cands = np.stack([q, q - 2 * np.pi, q + 2 * np.pi], axis=0)   # k = 0 first wins ties
    dist = np.maximum(np.maximum(lo - cands, cands - hi), 0.0)
    k = np.argmin(dist, axis=0)
    return np.take_along_axis(cands, k[None], axis=0)[0]


def decode_joints(y, mode):
    if mode == "angle":
        return y
    if mode == "sincos":
        return to_sampling_range(np.arctan2(y[:, :6], y[:, 6:]))
    raise ValueError(mode)


def split_indices(n, seed, frac=(0.70, 0.15, 0.15)):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_tr = int(frac[0] * n)
    n_va = int(frac[1] * n)
    return perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]


def sha256_array(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def save_dataset(path, q, T, meta):
    np.savez_compressed(path, q=q, T=T)
    meta = dict(meta, sha256=sha256_array(q, T), n=int(q.shape[0]))
    with open(str(path).replace(".npz", ".json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def load_dataset(path):
    d = np.load(path)
    return d["q"], d["T"]
