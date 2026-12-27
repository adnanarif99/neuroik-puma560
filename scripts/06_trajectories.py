"""Point-to-point reaching and continuous Cartesian trajectory tracking with the ANN.

python scripts/06_trajectories.py [--exp E3_xyz_6d_sincos]
For every target pose the joint command comes from ANN inference (pure ANN), and
separately from ANN + LM refinement (hybrid, our extension). The analytical IK in
the same branch is the reference. Outputs results/trajectories/*.csv, results/
tables/trajectory_summary.{json,md}, results/figures/traj_*.png and GIF animations.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from neuroik import data as D  # noqa: E402
from neuroik import puma560 as P  # noqa: E402
from neuroik import trajectory as TR  # noqa: E402
from neuroik.ik_analytical import ik_branch  # noqa: E402
from neuroik.ik_numerical import ik_dls  # noqa: E402
from neuroik.model import load_model  # noqa: E402
from neuroik.rotations import rot_angle_between  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--exp", default=None, help="model to use (default: best ANN in eval_summary.json)")
ap.add_argument("--no-gif", action="store_true")
args = ap.parse_args()
cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "default.yaml")))
BR = tuple(cfg["dataset"]["branch"])
nc = cfg["numerical_ik"]
OUT = os.path.join(ROOT, "results", "trajectories")
FIG = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT, exist_ok=True)

exp = args.exp
if exp is None:
    ev = json.load(open(os.path.join(ROOT, "results", "tables", "eval_summary.json")))
    exp = min((r for r in ev if r["method"].startswith("ANN E") and "E0" not in r["method"]),
              key=lambda r: r["pos_err_mean_mm"])["method"].split(" ", 1)[1]
model, ck = load_model(os.path.join(ROOT, "models", f"{exp}.pt"))
print("using model", exp)


def ann_ik(T):
    return D.decode_joints(model.predict(D.pose_features(T, ck["input_mode"])), ck["output_mode"])


def errors(q, T):
    Tq = P.fk(q)
    return (1e3 * np.linalg.norm(Tq[:, :3, 3] - T[:, :3, 3], axis=1),
            np.rad2deg(rot_angle_between(Tq[:, :3, :3], T[:, :3, :3])))


# --- task definitions (targets built from in-branch joint configurations) ----------
qA = np.array([0.3, 0.6, -2.6, 0.4, 0.8, 0.2])
qB = np.array([-0.5, 0.9, -2.9, -0.3, 0.6, -0.4])
qC = np.array([0.1, 0.7, -2.7, 0.0, 0.9, 0.0])
for qq in (qA, qB, qC):
    assert tuple(P.branch_labels(qq)) == BR and P.within_limits(qq)
TA, TB, TC = P.fk(qA), P.fk(qB), P.fk(qC)
tasks = {
    "p2p_line": TR.straight_line(TA, TB, 200),
    "circle_r10cm": TR.circle(TC[:3, 3], 0.10, TC[:3, :3], 300, normal=(1, 0, 0)),
    "figure8_tilting": TR.figure_eight(TC[:3, 3], 0.12, TC[:3, :3], 400, tilt_deg=15),
}

# Point-to-point reaching: 200 random in-branch start/goal pairs, final-pose accuracy
rng = np.random.default_rng(cfg["seed"] + 7)
g = D.generate(200, cfg["seed"] + 99, branch=BR)
Tg = g["T"]
qg_ann = ann_ik(Tg)
pe, re = errors(qg_ann, Tg)
rh = ik_dls(Tg, qg_ann, **nc)
pe_h, re_h = errors(rh["q"], Tg)
summary = {"model": exp, "p2p_random_goals": {
    "n": 200, "ann_pos_mean_mm": float(pe.mean()), "ann_pos_max_mm": float(pe.max()),
    "ann_rot_mean_deg": float(re.mean()), "hybrid_pos_max_mm": float(pe_h.max()),
    "hybrid_success": float(rh["converged"].mean()), "hybrid_median_iters": float(np.median(rh["iters"]))}}

for name, T in tasks.items():
    qa, va = ik_branch(T, *BR)
    q_ann = ann_ik(T)
    rh = ik_dls(T, q_ann, **nc)
    q_hyb = rh["q"]
    pe_a, re_a = errors(q_ann, T)
    pe_h, re_h = errors(q_hyb, T)
    pe_r, _ = errors(qa, T)
    jump = lambda q: np.rad2deg(np.max(np.abs(P.wrap_to_pi(np.diff(q, axis=0))), axis=1))  # noqa: E731
    summary[name] = {
        "n_waypoints": len(T), "analytical_valid_frac": float(va.mean()),
        "analytical_pos_max_mm": float(pe_r.max()),
        "ann_pos_mean_mm": float(pe_a.mean()), "ann_pos_max_mm": float(pe_a.max()),
        "ann_rot_mean_deg": float(re_a.mean()), "ann_rot_max_deg": float(re_a.max()),
        "ann_joint_mae_vs_analytical_deg": float(np.mean(np.abs(np.rad2deg(P.wrap_to_pi(q_ann - qa))))),
        "ann_max_joint_step_deg": float(jump(q_ann).max()), "analytical_max_joint_step_deg": float(jump(qa).max()),
        "hybrid_pos_max_mm": float(pe_h.max()), "hybrid_rot_max_deg": float(re_h.max()),
        "hybrid_success": float(rh["converged"].mean()), "hybrid_median_iters": float(np.median(rh["iters"])),
        "hybrid_same_branch_frac": float(np.mean(np.all(P.branch_labels(q_hyb) == np.array(BR), 1))),
    }
    hdr = ["k"] + [f"x_des,y_des,z_des"] + [f"q{j}_ann" for j in range(1, 7)] + [f"q{j}_hyb" for j in range(1, 7)] + \
          [f"q{j}_ana" for j in range(1, 7)] + ["pos_err_ann_mm", "rot_err_ann_deg", "pos_err_hyb_mm"]
    arr = np.column_stack([np.arange(len(T)), T[:, :3, 3], q_ann, q_hyb, qa, pe_a, re_a, pe_h])
    np.savetxt(os.path.join(OUT, f"{name}.csv"), arr, delimiter=",", header=",".join(hdr), comments="", fmt="%.9g")

    # figure: path + errors + joints
    pa = P.fk(q_ann)[:, :3, 3]
    fig = plt.figure(figsize=(11, 3.6))
    ax = fig.add_subplot(131, projection="3d")
    ax.plot(*T[:, :3, 3].T, "k-", lw=1.5, label="desired")
    ax.plot(*pa.T, "C1--", lw=1, label="ANN (FK of prediction)")
    ax.set_title(name); ax.legend(fontsize=7)
    ax2 = fig.add_subplot(132)
    ax2.semilogy(pe_a, label="ANN pos err (mm)"); ax2.semilogy(np.maximum(pe_h, 1e-9), label="hybrid pos err (mm)")
    ax2.semilogy(re_a, label="ANN rot err (deg)"); ax2.set_xlabel("waypoint"); ax2.grid(alpha=.3); ax2.legend(fontsize=7)
    ax3 = fig.add_subplot(133)
    for j in range(6):
        ax3.plot(np.rad2deg(qa[:, j]), "k-", lw=.6)
        ax3.plot(np.rad2deg(q_ann[:, j]), "--", lw=1, label=f"q{j+1}")
    ax3.set_xlabel("waypoint"); ax3.set_ylabel("deg (solid black = analytical)"); ax3.legend(fontsize=6, ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"traj_{name}.png"), dpi=130); plt.close(fig)

    if not args.no_gif:
        F = P.fk_all(q_ann)
        fig = plt.figure(figsize=(4.8, 4.8))
        ax = fig.add_subplot(111, projection="3d")
        frames = list(range(0, len(T), max(1, len(T) // 60)))

        def draw(k):
            ax.cla()
            pts = F[k, :, :3, 3]
            ax.plot(*pts.T, "o-", color="C0", lw=3, ms=4)
            ax.plot(*T[:, :3, 3].T, "k-", lw=.8)
            ax.plot(*pa[:k + 1].T, "C1-", lw=1.5)
            ax.set_xlim(-0.6, 0.8); ax.set_ylim(-0.7, 0.7); ax.set_zlim(-0.3, 1.0)
            ax.set_title(f"{name} | ANN IK | k={k}", fontsize=9)
        anim = FuncAnimation(fig, draw, frames=frames)
        anim.save(os.path.join(FIG, f"anim_{name}.gif"), writer=PillowWriter(fps=15))
        plt.close(fig)
    print(name, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in summary[name].items()}))

json.dump(summary, open(os.path.join(ROOT, "results", "tables", "trajectory_summary.json"), "w"), indent=2)
with open(os.path.join(ROOT, "results", "tables", "trajectory_summary.md"), "w") as f:
    f.write(f"Model: {exp}\n\n| Task | N | ANN pos mean (mm) | ANN pos max (mm) | ANN rot mean (deg) | "
            "ANN max joint step (deg) | Analytical max joint step (deg) | Hybrid pos max (mm) | Hybrid success |\n"
            "|---|---|---|---|---|---|---|---|---|\n")
    for name in tasks:
        s = summary[name]
        f.write(f"| {name} | {s['n_waypoints']} | {s['ann_pos_mean_mm']:.2f} | {s['ann_pos_max_mm']:.2f} | "
                f"{s['ann_rot_mean_deg']:.2f} | {s['ann_max_joint_step_deg']:.2f} | {s['analytical_max_joint_step_deg']:.2f} | "
                f"{s['hybrid_pos_max_mm']:.2e} | {s['hybrid_success']:.3f} |\n")
    s = summary["p2p_random_goals"]
    f.write(f"\nPoint-to-point, 200 random in-branch goals: ANN final pos error mean {s['ann_pos_mean_mm']:.2f} mm "
            f"(max {s['ann_pos_max_mm']:.2f}); hybrid max {s['hybrid_pos_max_mm']:.2e} mm, success {s['hybrid_success']:.3f}.\n")
print(open(os.path.join(ROOT, "results", "tables", "trajectory_summary.md")).read())
