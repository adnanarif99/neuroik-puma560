"""Kinematic model validation (plain Python; no pytest needed).

Run:  python tests/test_kinematics.py
Writes results/tables/kinematics_validation.json and exits non-zero on failure.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from neuroik import puma560 as P  # noqa: E402
from neuroik.ik_analytical import BRANCHES, ik_all, ik_branch  # noqa: E402
from neuroik.ik_numerical import ik_dls  # noqa: E402
from neuroik.rotations import rot_angle_between, rot_log, rot_to_rpy, rpy_to_rot  # noqa: E402

rng = np.random.default_rng(12345)
report = {}
failures = []


def check(name, cond, info):
    report[name] = {"pass": bool(cond), **info}
    print(f"[{'PASS' if cond else 'FAIL'}] {name}: {info}")
    if not cond:
        failures.append(name)


def sample_q(n):
    lo, hi = P.QLIM[:, 0].copy(), P.QLIM[:, 1].copy()
    lo[5], hi[5] = -np.pi, np.pi
    return rng.uniform(lo, hi, size=(n, 6))


# 1. Reference poses (Corke RTB mdl_puma560: fkine(qz) = transl(0.4521, -0.1500, 0.4318))
T0 = P.fk(P.QZ)
ref_p = np.array([0.4521, -0.15005, 0.4318])
check("fk_qz_reference", np.allclose(T0[:3, 3], ref_p, atol=1e-4) and np.allclose(T0[:3, :3], np.eye(3), atol=1e-12),
      {"p": T0[:3, 3].round(5).tolist(), "R_is_identity": bool(np.allclose(T0[:3, :3], np.eye(3)))})
Tr = P.fk(P.QR)
check("fk_qr_reference", np.allclose(Tr[:3, 3], [0.0203, -0.15005, 0.8636], atol=1e-4),
      {"p": Tr[:3, 3].round(5).tolist(), "expected": [0.0203, -0.15005, 0.8636]})

# 2. Closed-form position equations vs. matrix FK
q = sample_q(20000)
T = P.fk(q)
x = P.A2 * np.cos(q[:, 1]) + P.A3 * np.cos(q[:, 1] + q[:, 2]) - P.D4 * np.sin(q[:, 1] + q[:, 2])
y = P.A2 * np.sin(q[:, 1]) + P.A3 * np.sin(q[:, 1] + q[:, 2]) + P.D4 * np.cos(q[:, 1] + q[:, 2])
p_cf = np.stack([np.cos(q[:, 0]) * x + P.D3 * np.sin(q[:, 0]), np.sin(q[:, 0]) * x - P.D3 * np.cos(q[:, 0]), y], 1)
err = np.abs(p_cf - T[:, :3, 3]).max()
check("fk_closed_form_position", err < 1e-12, {"max_abs_err_m": float(err)})
orth = np.abs(np.swapaxes(T[:, :3, :3], 1, 2) @ T[:, :3, :3] - np.eye(3)).max()
check("fk_rotation_orthonormal", orth < 1e-12, {"max_err": float(orth)})

# 3. Jacobian vs. central finite differences
qj = sample_q(200)
J = P.jacobian(qj)
h = 1e-6
Jn = np.zeros_like(J)
for i in range(6):
    dq = np.zeros(6); dq[i] = h
    Tp, Tm = P.fk(qj + dq), P.fk(qj - dq)
    Jn[:, :3, i] = (Tp[:, :3, 3] - Tm[:, :3, 3]) / (2 * h)
    Rd = (Tp[:, :3, :3] - Tm[:, :3, :3]) / (2 * h)
    S = Rd @ np.swapaxes(P.fk(qj)[:, :3, :3], 1, 2)  # skew(w)
    Jn[:, 3:, i] = np.stack([S[:, 2, 1], S[:, 0, 2], S[:, 1, 0]], 1)
jerr = np.abs(J - Jn).max()
check("jacobian_finite_difference", jerr < 1e-6, {"max_abs_err": float(jerr)})

# 4. Rotation helpers
Rr = P.fk(sample_q(5000))[:, :3, :3]
check("rpy_roundtrip", np.abs(rpy_to_rot(rot_to_rpy(Rr)) - Rr).max() < 1e-10,
      {"max_err": float(np.abs(rpy_to_rot(rot_to_rpy(Rr)) - Rr).max())})
ang = rot_angle_between(np.broadcast_to(np.eye(3), Rr.shape), Rr)
check("rot_log_norm_equals_angle", np.abs(np.linalg.norm(rot_log(Rr), axis=1) - ang).max() < 1e-7, {})

# 5. Analytical IK: every returned solution reproduces the pose; original q recovered
n = 20000
q = sample_q(n)
T = P.fk(q)
t0 = time.perf_counter()
q_all, v_all = ik_all(T)
t_all = time.perf_counter() - t0
T_sol = P.fk(q_all.reshape(-1, 6)).reshape(n, 8, 4, 4)
pe = np.linalg.norm(T_sol[..., :3, 3] - T[:, None, :3, 3], axis=-1)
re = rot_angle_between(T_sol[..., :3, :3], np.broadcast_to(T[:, None, :3, :3], T_sol[..., :3, :3].shape))
pe_v, re_v = pe[v_all], re[v_all]
check("analytical_all_solutions_fk_consistent", pe_v.max() < 1e-9 and re_v.max() < 1e-6,
      {"n_solutions": int(v_all.sum()), "max_pos_err_m": float(pe_v.max()), "max_rot_err_rad": float(re_v.max()),
       "mean_valid_solutions_per_pose": float(v_all.sum(1).mean())})
lab = P.branch_labels(q)
bidx = np.array([BRANCHES.index(tuple(l)) for l in lab])
q_rec = q_all[np.arange(n), bidx]
rec_err = np.abs(P.wrap_to_pi(q_rec - q)).max(1)
nonsing = np.abs(q[:, 4]) > 1e-3
check("analytical_recovers_ground_truth_branch", np.all(v_all[np.arange(n), bidx]) and rec_err[nonsing].max() < 1e-7,
      {"max_joint_err_rad_nonsingular": float(rec_err[nonsing].max()), "time_per_pose_8sol_us": 1e6 * t_all / n})

# 6. Numerical DLS from a perturbed seed and from a fixed home seed
qs = sample_q(2000)
Ts = P.fk(qs)
seed_near = np.clip(qs + rng.normal(0, 0.1, qs.shape), P.QLIM[:, 0], P.QLIM[:, 1])
r_near = ik_dls(Ts, seed_near)
r_home = ik_dls(Ts, P.QN)
check("dls_converges_from_near_seed", r_near["converged"].mean() > 0.99,
      {"success_rate": float(r_near["converged"].mean()), "median_iters": float(np.median(r_near["iters"]))})
report["dls_from_home_seed_info"] = {"success_rate": float(r_home["converged"].mean()),
                                     "median_iters": float(np.median(r_home["iters"]))}
print("[INFO] dls_from_home_seed:", report["dls_from_home_seed_info"])

os.makedirs(os.path.join(ROOT, "results", "tables"), exist_ok=True)
with open(os.path.join(ROOT, "results", "tables", "kinematics_validation.json"), "w") as f:
    json.dump(report, f, indent=2)
print(f"\n{len(report) - 1 - len(failures)} checks passed, {len(failures)} failed")
sys.exit(1 if failures else 0)
