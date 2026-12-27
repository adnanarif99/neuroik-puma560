"""Analyse the ROS 2 / Gazebo runs recorded by the demo_tasks node.

python scripts/08_analyze_gazebo.py --run results/gazebo/<run>
Per task it reports:
  ANN IK error     FK(commanded q) vs desired pose     (the network's own error)
  joint tracking   measured q (Gazebo /joint_states) vs commanded q at the same sim time
  task tracking    FK(measured q) vs desired pose      (what the robot actually did)
  sim consistency  Gazebo link6 pose (in base_link) vs FK(measured q)   (URDF/model check)
Outputs in the run folder: summary.json, summary.md, <task>.png, and <task>.gif if camera frames exist.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from neuroik import puma560 as P  # noqa: E402
from neuroik.rotations import rot_angle_between  # noqa: E402

BASE_IN_WORLD = np.array([0.0, 0.0, 0.66])  # world_to_base joint in the generated URDF


def quat_to_R(q):
    x, y, z, w = q.T
    R = np.empty((len(q), 3, 3))
    R[:, 0] = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], 1)
    R[:, 1] = np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], 1)
    R[:, 2] = np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1)
    return R


def interp_rows(t_src, Y, t_q):
    return np.stack([np.interp(t_q, t_src, Y[:, j]) for j in range(Y.shape[1])], 1)


def task_err(Tq, Td):
    return (1e3 * np.linalg.norm(Tq[:, :3, 3] - Td[:, :3, 3], axis=1),
            np.rad2deg(rot_angle_between(Tq[:, :3, :3], Td[:, :3, :3])))


ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
args = ap.parse_args()
run = args.run if os.path.isabs(args.run) else os.path.join(ROOT, args.run)
summary = {}
for name in ["p2p_A", "p2p_B", "line", "circle", "figure8"]:
    f = os.path.join(run, f"{name}.npz")
    if not os.path.exists(f):
        continue
    d = np.load(f, allow_pickle=False)
    T_des, cmd, js, gz = d["T_des"], d["cmd"], d["js"], d["gz"]
    kind = str(d["kind"])
    t_wp = float(d["cmd_t0"]) + cmd[:, 0]             # sim time each commanded point is due
    q_cmd = cmd[:, 1:]
    js = js[np.argsort(js[:, 0])]
    if kind == "p2p":
        t_eval = np.array([js[-1, 0]])                 # final state after settling
    else:
        t_eval = t_wp
    q_meas = interp_rows(js[:, 0], js[:, 1:], t_eval)
    pe_ann, re_ann = task_err(P.fk(q_cmd), T_des)
    pe_trk, re_trk = task_err(P.fk(q_meas), T_des)
    jerr = np.rad2deg(np.abs(P.wrap_to_pi(q_meas - (q_cmd if kind != "p2p" else q_cmd[-1:]))))
    s = {"kind": kind, "n_waypoints": int(len(T_des)), "n_joint_state_samples": int(len(js)),
         "ann_ik_pos_mean_mm": float(pe_ann.mean()), "ann_ik_pos_max_mm": float(pe_ann.max()),
         "ann_ik_rot_mean_deg": float(re_ann.mean()),
         "exec_task_pos_mean_mm": float(pe_trk.mean()), "exec_task_pos_max_mm": float(pe_trk.max()),
         "exec_task_rot_mean_deg": float(re_trk.mean()),
         "joint_tracking_mean_deg": float(jerr.mean()), "joint_tracking_max_deg": float(jerr.max())}
    # Gazebo's own link6 pose vs FK of the measured joints
    if len(gz):
        gz = gz[np.argsort(gz[:, 0])]
        Tl = np.tile(np.eye(4), (len(gz), 1, 1))
        Tl[:, :3, :3] = quat_to_R(gz[:, 4:8]); Tl[:, :3, 3] = gz[:, 1:4]
        if np.all(np.isfinite(gz[:, 8:15])):
            Tb = np.tile(np.eye(4), (len(gz), 1, 1))
            Tb[:, :3, :3] = quat_to_R(gz[:, 11:15]); Tb[:, :3, 3] = gz[:, 8:11]
            T_gz = np.linalg.inv(Tb) @ Tl
            s["gz_base_source"] = "base_link pose from Gazebo"
        else:
            T_gz = Tl.copy(); T_gz[:, :3, 3] -= BASE_IN_WORLD
            s["gz_base_source"] = "fixed base offset (0, 0, 0.66)"
        q_at_gz = interp_rows(js[:, 0], js[:, 1:], gz[:, 0])
        inside = (gz[:, 0] >= js[0, 0]) & (gz[:, 0] <= js[-1, 0])
        pe_c, re_c = task_err(T_gz[inside], P.fk(q_at_gz[inside]))
        s.update({"sim_consistency_pos_median_mm": float(np.median(pe_c)), "sim_consistency_pos_p95_mm": float(np.percentile(pe_c, 95)),
                  "sim_consistency_rot_median_deg": float(np.median(re_c))})
    summary[name] = s

    # figure
    fig = plt.figure(figsize=(12, 3.6))
    ax = fig.add_subplot(131, projection="3d")
    ax.plot(*T_des[:, :3, 3].T, "k-", lw=2, label="desired")
    ax.plot(*P.fk(q_cmd)[:, :3, 3].T, "C1--", label="FK(ANN command)")
    pm = P.fk(js[:, 1:])[:, :3, 3]
    ax.plot(*pm.T, "C0-", lw=.8, label="FK(Gazebo joints)")
    if kind == "p2p":
        ax.scatter(*T_des[0, :3, 3], c="k", s=30)
    ax.set_title(f"{name} (Gazebo)"); ax.legend(fontsize=6)
    ax2 = fig.add_subplot(132)
    tt = t_eval - t_eval[0]
    if kind != "p2p":
        ax2.plot(tt, pe_ann, "C1", label="ANN IK pos err (mm)")
        ax2.plot(tt, pe_trk, "C0", label="executed pos err (mm)")
        ax2.set_xlabel("time along path (s)")
    else:
        Td_all = np.repeat(T_des, len(js), 0)
        e_all, _ = task_err(P.fk(js[:, 1:]), Td_all)
        ax2.semilogy(js[:, 0] - js[0, 0], e_all, "C0", label="pos err to goal (mm)")
        ax2.axhline(pe_ann[0], color="C1", ls="--", label="ANN IK error (mm)")
        ax2.set_xlabel("sim time (s)")
    ax2.grid(alpha=.3); ax2.legend(fontsize=7)
    ax3 = fig.add_subplot(133)
    for j in range(6):
        ax3.plot(js[:, 0] - js[0, 0], np.rad2deg(js[:, 1 + j]), lw=1, label=f"q{j + 1}")
        ax3.plot(t_wp - js[0, 0], np.rad2deg(q_cmd[:, j]), "k:", lw=.8)
    ax3.set_xlabel("sim time (s)"); ax3.set_ylabel("deg (dotted = ANN command)"); ax3.legend(fontsize=6, ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(run, f"{name}.png"), dpi=130); plt.close(fig)

    frames = d["frames"]
    if frames.ndim == 4 and len(frames) > 1 and frames.shape[1] > 1:
        from PIL import Image
        ims = [Image.fromarray(fr) for fr in frames]
        ims[0].save(os.path.join(run, f"{name}.gif"), save_all=True, append_images=ims[1:], duration=200, loop=0)
        ims[len(ims) // 2].save(os.path.join(run, f"{name}_frame.png"))
        summary[name]["camera_frames"] = int(len(frames))

json.dump(summary, open(os.path.join(run, "summary.json"), "w"), indent=2)
with open(os.path.join(run, "summary.md"), "w") as fh:
    fh.write("| Task | ANN IK pos err mean / max (mm) | ANN IK rot mean (deg) | Executed pos err mean / max (mm) | "
             "Executed rot mean (deg) | Joint tracking mean / max (deg) | Gazebo vs FK pos median (mm) |\n|---|---|---|---|---|---|---|\n")
    for n, s in summary.items():
        fh.write(f"| {n} | {s['ann_ik_pos_mean_mm']:.2f} / {s['ann_ik_pos_max_mm']:.2f} | {s['ann_ik_rot_mean_deg']:.2f} | "
                 f"{s['exec_task_pos_mean_mm']:.2f} / {s['exec_task_pos_max_mm']:.2f} | {s['exec_task_rot_mean_deg']:.2f} | "
                 f"{s['joint_tracking_mean_deg']:.3f} / {s['joint_tracking_max_deg']:.3f} | "
                 f"{s.get('sim_consistency_pos_median_mm', float('nan')):.3f} |\n")
print(open(os.path.join(run, "summary.md")).read())
