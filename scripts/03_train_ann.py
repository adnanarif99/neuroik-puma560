"""Train one ANN experiment defined in configs/default.yaml.

python scripts/03_train_ann.py --exp E1_xyz_rpy_angle [--threads 3] [--max-epochs N]
Outputs: models/<exp>.pt, logs/<exp>_train.csv, logs/<exp>_train.log (stdout)
"""
import argparse
import csv
import json
import os
import platform
import random
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import yaml  # noqa: E402

from neuroik import data as D  # noqa: E402
from neuroik.model import IKNet, n_params, save_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--threads", type=int, default=None)
ap.add_argument("--max-epochs", type=int, default=None)
args = ap.parse_args()

cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "default.yaml")))
tc = cfg["train"]
spec = cfg["experiments"][args.exp]
in_mode, out_mode, which = spec[:3]
tc = dict(tc, **(spec[3] if len(spec) > 3 else {}))
seed = cfg["seed"]
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.set_num_threads(args.threads or tc["torch_threads"])
max_epochs = args.max_epochs or tc["max_epochs"]

ds, spf = {"branch": ("puma560_branch", "splits_branch"), "branch_1m": ("puma560_branch_1m", "splits_branch_1m"),
           "all": ("puma560_allbranches", "splits_all")}[which]
q, T = D.load_dataset(os.path.join(ROOT, "data", ds + ".npz"))
sp = np.load(os.path.join(ROOT, "data", spf + ".npz"))
X = D.pose_features(T, in_mode)
Y = D.joint_targets(q, out_mode)
tr, va = sp["train"], sp["val"]
x_mean, x_std = X[tr].mean(0), X[tr].std(0) + 1e-12
y_mean, y_std = Y[tr].mean(0), Y[tr].std(0) + 1e-12

model = IKNet(X.shape[1], Y.shape[1], tc["hidden"], tc["activation"], x_mean, x_std, y_mean, y_std)
f32 = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
Xtr, Ytr = f32((X[tr] - x_mean) / x_std), f32((Y[tr] - y_mean) / y_std)
Xva, Yva = f32((X[va] - x_mean) / x_std), f32((Y[va] - y_mean) / y_std)

opt = torch.optim.Adam(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=tc["lr_factor"], patience=tc["lr_patience"],
                                                   min_lr=tc["min_lr"])
loss_fn = torch.nn.MSELoss()
gen = torch.Generator().manual_seed(seed)
os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
log_path = os.path.join(ROOT, "logs", f"{args.exp}_train.csv")
model_path = os.path.join(ROOT, "models", f"{args.exp}.pt")
print(f"exp={args.exp} in={in_mode} out={out_mode} data={ds} n_train={len(tr)} n_val={len(va)} "
      f"params={n_params(model)} threads={torch.get_num_threads()}", flush=True)

best, best_ep, bad = np.inf, -1, 0
t_start = time.time()
with open(log_path, "w", newline="") as fcsv:
    w = csv.writer(fcsv)
    w.writerow(["epoch", "train_mse_norm", "val_mse_norm", "lr", "elapsed_s"])
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(Xtr.shape[0], generator=gen)
        tot = 0.0
        for i in range(0, Xtr.shape[0], tc["batch_size"]):
            b = perm[i:i + tc["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(model.forward_normalized(Xtr[b]), Ytr[b])
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        tr_loss = tot / Xtr.shape[0]
        model.eval()
        with torch.no_grad():
            va_loss = loss_fn(model.forward_normalized(Xva), Yva).item()
        sched.step(va_loss)
        lr = opt.param_groups[0]["lr"]
        w.writerow([ep, tr_loss, va_loss, lr, round(time.time() - t_start, 2)])
        fcsv.flush()
        if va_loss < best - 1e-9:
            best, best_ep, bad = va_loss, ep, 0
            save_model(model, model_path, {
                "exp": args.exp, "input_mode": in_mode, "output_mode": out_mode, "dataset": ds,
                "epoch": ep, "val_mse_norm": va_loss, "seed": seed, "train_cfg": tc,
                "versions": {"python": platform.python_version(), "torch": torch.__version__,
                             "numpy": np.__version__}})
        else:
            bad += 1
        if ep % 10 == 0 or ep == 1:
            print(f"ep {ep:4d} train {tr_loss:.3e} val {va_loss:.3e} lr {lr:.1e} best@{best_ep} "
                  f"t={time.time() - t_start:.0f}s", flush=True)
        if bad >= tc["patience"]:
            print(f"early stop at epoch {ep} (best {best_ep})", flush=True)
            break

summary = {"exp": args.exp, "best_epoch": best_ep, "best_val_mse_norm": best, "epochs_run": ep,
           "train_time_s": round(time.time() - t_start, 1), "params": n_params(model)}
print(json.dumps(summary), flush=True)
json.dump(summary, open(os.path.join(ROOT, "logs", f"{args.exp}_train_summary.json"), "w"), indent=2)
