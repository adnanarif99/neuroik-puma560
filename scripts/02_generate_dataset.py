"""Generate the FK-based datasets and the MATLAB export.

python scripts/02_generate_dataset.py
Outputs: data/puma560_branch.npz/.json, data/puma560_allbranches.npz/.json,
         data/splits_branch.npz, data/splits_all.npz, matlab/data/test_subset.csv
"""
import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from neuroik import data as D  # noqa: E402
from neuroik import puma560 as P  # noqa: E402
from neuroik.ik_analytical import ik_all  # noqa: E402

cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "default.yaml")))
seed = cfg["seed"]
dc = cfg["dataset"]
os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)

common = {"robot": "PUMA 560 (standard DH, Corke mdl_puma560)", "units": "m, rad",
          "sampling": "uniform in joint limits, q6 in [-pi, pi]",
          "dh_a": P.DH_A.tolist(), "dh_d": P.DH_D.tolist(), "dh_alpha": P.DH_ALPHA.tolist(),
          "qlim_deg": P.QLIM_DEG.tolist()}

# Branch-restricted dataset (main)
d = D.generate(dc["n_samples"], seed, branch=tuple(dc["branch"]))
meta = D.save_dataset(os.path.join(ROOT, "data", "puma560_branch.npz"), d["q"], d["T"],
                      dict(common, seed=seed, branch=dc["branch"], branch_name=dc["branch_name"]))
tr, va, te = D.split_indices(len(d["q"]), seed, dc["split"])
np.savez(os.path.join(ROOT, "data", "splits_branch.npz"), train=tr, val=va, test=te)
print("branch dataset:", meta["n"], "sha256", meta["sha256"][:16])

# Sanity: each branch pose has exactly one in-limit analytical solution in this branch
from neuroik.ik_analytical import BRANCHES  # noqa: E402
qa, va_ = ik_all(d["T"][:20000])
bi = BRANCHES.index(tuple(dc["branch"]))
rec = np.abs(P.wrap_to_pi(qa[:, bi] - d["q"][:20000])).max(1)
print("analytical IK recovers labels (non-singular |q5|>1e-3):",
      float(rec[np.abs(d["q"][:20000, 4]) > 1e-3].max()))

# All-branch dataset (ablation E0: multi-valued IK)
d2 = D.generate(dc["all_branches_n_samples"], seed + 1, branch=None)
meta2 = D.save_dataset(os.path.join(ROOT, "data", "puma560_allbranches.npz"), d2["q"], d2["T"],
                       dict(common, seed=seed + 1, branch=None))
tr2, va2, te2 = D.split_indices(len(d2["q"]), seed + 1, dc["split"])
np.savez(os.path.join(ROOT, "data", "splits_all.npz"), train=tr2, val=va2, test=te2)
print("all-branch dataset:", meta2["n"], "sha256", meta2["sha256"][:16])

# MATLAB export: first N test samples of the branch dataset (q, position, R row-major)
os.makedirs(os.path.join(ROOT, "matlab", "data"), exist_ok=True)
sel = te[:dc["matlab_export_n"]]
q, T = d["q"][sel], d["T"][sel]
arr = np.concatenate([sel[:, None], q, T[:, :3, 3], T[:, :3, :3].reshape(-1, 9)], 1)
hdr = "idx,q1,q2,q3,q4,q5,q6,px,py,pz,r11,r12,r13,r21,r22,r23,r31,r32,r33"
np.savetxt(os.path.join(ROOT, "matlab", "data", "test_subset.csv"), arr, delimiter=",", header=hdr,
           comments="", fmt=["%d"] + ["%.17g"] * 18)
print("MATLAB export:", arr.shape)

# Large branch dataset for E4/E5. Same seed => its first n_samples rows equal the main set,
# so validation and test indices are reused unchanged and all models share one test set.
if dc.get("n_samples_large"):
    dl = D.generate(dc["n_samples_large"], seed, branch=tuple(dc["branch"]))
    assert np.array_equal(dl["q"][:dc["n_samples"]], d["q"]), "large set does not extend the main set"
    metal = D.save_dataset(os.path.join(ROOT, "data", "puma560_branch_1m.npz"), dl["q"], dl["T"],
                           dict(common, seed=seed, branch=dc["branch"], branch_name=dc["branch_name"],
                                note="first n rows identical to puma560_branch.npz"))
    extra = np.arange(dc["n_samples"], dc["n_samples_large"])
    np.savez(os.path.join(ROOT, "data", "splits_branch_1m.npz"), train=np.concatenate([tr, extra]), val=va, test=te)
    print("large branch dataset:", metal["n"], "sha256", metal["sha256"][:16])
