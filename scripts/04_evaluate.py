"""Evaluate trained ANNs against analytical and numerical IK on the held-out test set.

python scripts/04_evaluate.py
Outputs: results/tables/eval_summary.json, results/tables/comparison.csv,
         results/tables/comparison.md, results/tables/per_joint.csv, results/figures/*.png
"""
import csv
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from neuroik import data as D  # noqa: E402
from neuroik import puma560 as P  # noqa: E402
from neuroik.ik_analytical import ik_all, ik_branch  # noqa: E402
from neuroik.ik_numerical import ik_dls  # noqa: E402
from neuroik.model import load_model, n_params  # noqa: E402
from neuroik.rotations import rot_angle_between  # noqa: E402

torch.set_num_threads(4)
cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "default.yaml")))
nc = cfg["numerical_ik"]
BR = tuple(cfg["dataset"]["branch"])
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
rng = np.random.default_rng(cfg["seed"])


def task_errors(q_pred, T_true):
    Tp = P.fk(q_pred)
    pe = np.linalg.norm(Tp[:, :3, 3] - T_true[:, :3, 3], axis=1)
    re = rot_angle_between(Tp[:, :3, :3], T_true[:, :3, :3])
    return pe, re


def summarize(name, q_pred, q_true, T_true, t_batch_us, t_single_us, extra=None):
    dq = np.rad2deg(P.wrap_to_pi(q_pred - q_true))
    pe, re = task_errors(q_pred, T_true)
    pe_mm, re_deg = pe * 1e3, np.rad2deg(re)
    var = np.var(q_true, axis=0)
    r2 = 1 - np.mean(np.deg2rad(dq) ** 2, axis=0) / var
    s = {
        "method": name, "n": int(len(q_true)),
        "joint_MAE_deg": float(np.mean(np.abs(dq))), "joint_RMSE_deg": float(np.sqrt(np.mean(dq ** 2))),
        "R2_mean": float(np.mean(r2)),
        "pos_err_mean_mm": float(pe_mm.mean()), "pos_err_median_mm": float(np.median(pe_mm)),
        "pos_err_p95_mm": float(np.percentile(pe_mm, 95)), "pos_err_max_mm": float(pe_mm.max()),
        "rot_err_mean_deg": float(re_deg.mean()), "rot_err_median_deg": float(np.median(re_deg)),
        "rot_err_p95_deg": float(np.percentile(re_deg, 95)),
        "frac_pos_lt_1mm": float(np.mean(pe_mm < 1)), "frac_pos_lt_10mm": float(np.mean(pe_mm < 10)),
        "frac_rot_lt_1deg": float(np.mean(re_deg < 1)),
        "time_batch_us_per_pose": float(t_batch_us), "time_single_us": float(t_single_us),
    }
    s.update(extra or {})
    per_joint = {"method": name, **{f"MAE_q{j+1}_deg": float(np.mean(np.abs(dq[:, j]))) for j in range(6)},
                 **{f"RMSE_q{j+1}_deg": float(np.sqrt(np.mean(dq[:, j] ** 2))) for j in range(6)},
                 **{f"R2_q{j+1}": float(r2[j]) for j in range(6)}}
    return s, per_joint, dq, pe_mm, re_deg


def time_single(fn, inputs, reps=500):
    ts = []
    for i in range(reps):
        x = inputs[i % len(inputs)]
        t0 = time.perf_counter()
        fn(x)
        ts.append(time.perf_counter() - t0)
    return 1e6 * float(np.median(ts))


# --- data -----------------------------------------------------------------
q, T = D.load_dataset(os.path.join(ROOT, "data", "puma560_branch.npz"))
te = np.load(os.path.join(ROOT, "data", "splits_branch.npz"))["test"]
q_te, T_te = q[te], T[te]
results, per_joint_rows, store = [], [], {}

# --- ANN models (branch dataset) ---------------------------------------------
ann_exps = [e for e, v in cfg["experiments"].items() if v[2].startswith("branch")]  # all share one test set
for exp in ann_exps:
    path = os.path.join(ROOT, "models", f"{exp}.pt")
    if not os.path.exists(path):
        print("missing model", path)
        continue
    m, ck = load_model(path)
    X = D.pose_features(T_te, ck["input_mode"]).astype(np.float32)
    Xt = torch.as_tensor(X)
    with torch.no_grad():
        m(Xt[:100])
        t0 = time.perf_counter()
        y = m(Xt).double().numpy()
        tb = 1e6 * (time.perf_counter() - t0) / len(X)
    q_pred = D.decode_joints(y, ck["output_mode"])

    def one(x, m=m):
        with torch.no_grad():
            return m(torch.as_tensor(x[None]))
    ts = time_single(one, X)
    s, pj, dq, pe, re = summarize(f"ANN {exp}", q_pred, q_te, T_te, tb, ts,
                                  {"params": n_params(m), "best_epoch": ck["epoch"],
                                   "input_mode": ck["input_mode"], "output_mode": ck["output_mode"]})
    results.append(s); per_joint_rows.append(pj)
    store[exp] = {"q_pred": q_pred, "dq": dq, "pe": pe, "re": re}
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}))

# --- Analytical IK (same branch) -------------------------------------------------
t0 = time.perf_counter()
qa, va = ik_branch(T_te, *BR)
tb = 1e6 * (time.perf_counter() - t0) / len(T_te)
ts = time_single(lambda Tm: ik_branch(Tm[None], *BR), T_te)
s, pj, *_ = summarize("Analytical (closed form, same branch)", qa, q_te, T_te, tb, ts,
                      {"valid_frac": float(va.mean())})
results.append(s); per_joint_rows.append(pj)
t0 = time.perf_counter()
ik_all(T_te)
results[-1]["time_batch_us_all8"] = 1e6 * (time.perf_counter() - t0) / len(T_te)
print("analytical", s["pos_err_max_mm"], s["joint_MAE_deg"])

# --- Numerical IK (LM) from the nominal pose qn -------------------------------------
sub = rng.choice(len(T_te), size=5000, replace=False)
t0 = time.perf_counter()
rn = ik_dls(T_te[sub], P.QN, **nc)
tb = 1e6 * (time.perf_counter() - t0) / len(sub)
ts = time_single(lambda Tm: ik_dls(Tm[None], P.QN, **nc), T_te[sub], reps=300)
same_branch = np.all(P.branch_labels(rn["q"]) == np.array(BR), axis=1)
s, pj, *_ = summarize("Numerical LM (seed q_n)", rn["q"], q_te[sub], T_te[sub], tb, ts,
                      {"success_rate": float(rn["converged"].mean()), "median_iters": float(np.median(rn["iters"])),
                       "same_branch_frac": float(same_branch.mean())})
results.append(s); per_joint_rows.append(pj)
print("numerical qn", s["success_rate"], s["median_iters"])

# --- Hybrid (extension): LM seeded by the best ANN -------------------------------------
best = min((r for r in results if r["method"].startswith("ANN")), key=lambda r: r["pos_err_mean_mm"])
best_exp = best["method"].split(" ", 1)[1]
q_seed = store[best_exp]["q_pred"][sub]
mb, ckb = load_model(os.path.join(ROOT, "models", f"{best_exp}.pt"))
t0 = time.perf_counter()
Xs = torch.as_tensor(D.pose_features(T_te[sub], ckb["input_mode"]).astype(np.float32))
with torch.no_grad():
    qs2 = D.decode_joints(mb(Xs).double().numpy(), ckb["output_mode"])
rh = ik_dls(T_te[sub], qs2, **nc)
tb = 1e6 * (time.perf_counter() - t0) / len(sub)


def hybrid_one(Tm):
    x = torch.as_tensor(D.pose_features(Tm[None], ckb["input_mode"]).astype(np.float32))
    with torch.no_grad():
        q0 = D.decode_joints(mb(x).double().numpy(), ckb["output_mode"])
    return ik_dls(Tm[None], q0, **nc)


ts = time_single(hybrid_one, T_te[sub], reps=300)
same_branch = np.all(P.branch_labels(rh["q"]) == np.array(BR), axis=1)
s, pj, *_ = summarize(f"Hybrid ANN({best_exp}) + LM", rh["q"], q_te[sub], T_te[sub], tb, ts,
                      {"success_rate": float(rh["converged"].mean()), "median_iters": float(np.median(rh["iters"])),
                       "same_branch_frac": float(same_branch.mean())})
results.append(s); per_joint_rows.append(pj)
print("hybrid", s["success_rate"], s["median_iters"])

# --- E0: ANN on the multi-valued (all-branch) dataset ------------------------------------
e0 = "E0_allbranches_xyz_rpy_angle"
if os.path.exists(os.path.join(ROOT, "models", f"{e0}.pt")):
    q2, T2 = D.load_dataset(os.path.join(ROOT, "data", "puma560_allbranches.npz"))
    te2 = np.load(os.path.join(ROOT, "data", "splits_all.npz"))["test"]
    m0, ck0 = load_model(os.path.join(ROOT, "models", f"{e0}.pt"))
    X0 = D.pose_features(T2[te2], ck0["input_mode"]).astype(np.float32)
    with torch.no_grad():
        t0 = time.perf_counter()
        qp0 = D.decode_joints(m0(torch.as_tensor(X0)).double().numpy(), ck0["output_mode"])
        tb = 1e6 * (time.perf_counter() - t0) / len(X0)
    s, pj, dq0, pe0, re0 = summarize(f"ANN {e0} (all-branch test set)", qp0, q2[te2], T2[te2], tb, float("nan"),
                                     {"input_mode": ck0["input_mode"], "output_mode": ck0["output_mode"]})
    results.append(s); per_joint_rows.append(pj)
    store[e0] = {"pe": pe0, "re": re0}

# --- tables -------------------------------------------------------------------------
json.dump(results, open(os.path.join(TAB, "eval_summary.json"), "w"), indent=2)
keys = sorted({k for r in results for k in r}, key=lambda k: (k != "method", k))
with open(os.path.join(TAB, "comparison.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(results)
with open(os.path.join(TAB, "per_joint.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(per_joint_rows[0].keys()))
    w.writeheader()
    w.writerows(per_joint_rows)
cols = [("method", "Method"), ("n", "N"), ("joint_MAE_deg", "Joint MAE (deg)"), ("joint_RMSE_deg", "Joint RMSE (deg)"),
        ("R2_mean", "R2"), ("pos_err_mean_mm", "Pos err mean (mm)"), ("pos_err_p95_mm", "Pos err p95 (mm)"),
        ("rot_err_mean_deg", "Rot err mean (deg)"), ("success_rate", "Success"),
        ("time_batch_us_per_pose", "Batch time (us/pose)"), ("time_single_us", "Single-query (us)")]


def fmt(v):
    if isinstance(v, float):
        return "n/a" if np.isnan(v) else (f"{v:.3g}" if abs(v) < 1e4 else f"{v:.0f}")
    return str(v) if v is not None else "-"


with open(os.path.join(TAB, "comparison.md"), "w") as f:
    f.write("| " + " | ".join(c[1] for c in cols) + " |\n|" + "---|" * len(cols) + "\n")
    for r in results:
        f.write("| " + " | ".join(fmt(r.get(c[0], None)) for c in cols) + " |\n")
print(open(os.path.join(TAB, "comparison.md")).read())

# --- figures ------------------------------------------------------------------------
plt.rcParams.update({"figure.dpi": 130, "font.size": 9})
# training curves
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for exp in cfg["experiments"]:
    p = os.path.join(ROOT, "logs", f"{exp}_train.csv")
    if os.path.exists(p):
        a = np.genfromtxt(p, delimiter=",", names=True)
        ax.semilogy(a["epoch"], a["val_mse_norm"], label=f"{exp} (val)")
ax.set_xlabel("epoch"); ax.set_ylabel("validation MSE (normalised targets)"); ax.grid(alpha=.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "training_curves.png")); plt.close(fig)

# position-error CDF
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for exp, d in store.items():
    x = np.sort(d["pe"]); ax.semilogx(np.maximum(x, 1e-6), np.linspace(0, 1, len(x)), label=exp)
ax.set_xlabel("end-effector position error (mm)"); ax.set_ylabel("CDF"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "position_error_cdf.png")); plt.close(fig)

# per-joint error histograms for the best model
dq = store[best_exp]["dq"]
fig, axs = plt.subplots(2, 3, figsize=(8, 4.6))
for j, ax in enumerate(axs.flat):
    ax.hist(dq[:, j], bins=120, color="C0")
    ax.set_title(f"q{j+1}: MAE {np.mean(np.abs(dq[:, j])):.3f} deg"); ax.set_xlabel("error (deg)")
fig.suptitle(f"Joint-angle errors, {best_exp}, test set"); fig.tight_layout()
fig.savefig(os.path.join(FIG, "joint_error_hist_best.png")); plt.close(fig)

# error vs |q5| (wrist singularity)
fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.4))
bins = np.linspace(0, np.deg2rad(100), 21)
cen = np.rad2deg(0.5 * (bins[1:] + bins[:-1]))
for exp, d in store.items():
    if exp == e0:
        continue
    q5 = np.abs(q_te[:, 4]); k = np.digitize(q5, bins) - 1
    ax[0].plot(cen, [np.median(np.abs(d["dq"][k == i]).max(1)) if np.any(k == i) else np.nan for i in range(20)], label=exp)
    ax[1].plot(cen, [np.median(d["pe"][k == i]) if np.any(k == i) else np.nan for i in range(20)], label=exp)
ax[0].set_xlabel("|q5| (deg)"); ax[0].set_ylabel("median max-joint error (deg)"); ax[0].set_yscale("log")
ax[1].set_xlabel("|q5| (deg)"); ax[1].set_ylabel("median position error (mm)"); ax[1].set_yscale("log")
for a in ax:
    a.grid(alpha=.3)
ax[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(os.path.join(FIG, "error_vs_q5.png")); plt.close(fig)

# predicted vs true for the best model
fig, axs = plt.subplots(2, 3, figsize=(8, 5))
qp = store[best_exp]["q_pred"]
idx = rng.choice(len(q_te), 4000, replace=False)
for j, ax in enumerate(axs.flat):
    ax.scatter(np.rad2deg(q_te[idx, j]), np.rad2deg(qp[idx, j]), s=1, alpha=.4)
    lim = np.rad2deg(P.QLIM[j]) if j != 5 else [-180, 180]
    ax.plot(lim, lim, "k--", lw=.6); ax.set_title(f"q{j+1}"); ax.set_xlabel("true (deg)"); ax.set_ylabel("pred (deg)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "pred_vs_true_best.png")); plt.close(fig)
print("best ANN:", best_exp)
