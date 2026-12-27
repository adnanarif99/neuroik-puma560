"""Export ANN weights (JSON) and Python ANN predictions on the MATLAB test subset.

python scripts/05_export_for_matlab.py
Outputs: matlab/data/ann_weights_<exp>.json, matlab/data/ann_pred_<exp>.csv
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from neuroik import data as D  # noqa: E402
from neuroik.model import load_model  # noqa: E402

A = np.loadtxt(os.path.join(ROOT, "matlab", "data", "test_subset.csv"), delimiter=",", skiprows=1)
T = np.zeros((len(A), 4, 4))
T[:, :3, 3] = A[:, 7:10]
T[:, :3, :3] = A[:, 10:19].reshape(-1, 3, 3)
T[:, 3, 3] = 1
for path in sorted(glob.glob(os.path.join(ROOT, "models", "E[1-9]*.pt"))):
    exp = os.path.basename(path)[:-3]
    m, ck = load_model(path)
    sd = {k: v.double().numpy() for k, v in m.state_dict().items()}
    lin = sorted({k.rsplit(".", 1)[0] for k in sd if k.startswith("net.")}, key=lambda s: int(s.split(".")[1]))
    W = {"exp": exp, "input_mode": ck["input_mode"], "output_mode": ck["output_mode"],
         "activation": ck["arch"]["activation"], "x_mean": sd["x_mean"].tolist(), "x_std": sd["x_std"].tolist(),
         "y_mean": sd["y_mean"].tolist(), "y_std": sd["y_std"].tolist(),
         "layers": [{"W": sd[f"{l}.weight"].tolist(), "b": sd[f"{l}.bias"].tolist()} for l in lin]}
    json.dump(W, open(os.path.join(ROOT, "matlab", "data", f"ann_weights_{exp}.json"), "w"))
    q = D.decode_joints(m.predict(D.pose_features(T, ck["input_mode"])), ck["output_mode"])
    np.savetxt(os.path.join(ROOT, "matlab", "data", f"ann_pred_{exp}.csv"), q, delimiter=",",
               header="q1,q2,q3,q4,q5,q6", comments="", fmt="%.17g")
    print("exported", exp, len(lin), "linear layers")
