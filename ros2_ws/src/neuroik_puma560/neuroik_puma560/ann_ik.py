"""ANN IK inference for ROS: forward pass of the trained IKNet from its exported weights.

The weights JSON is produced by scripts/05_export_for_matlab.py from models/<exp>.pt.
The arithmetic is identical to IKNet.forward (standardise -> Linear/tanh x4 -> Linear
-> de-standardise); it was checked against PyTorch to <= 1.1e-4 rad (float32 vs float64)
in both Python and MATLAB. Feature encoding and angle decoding reuse the repository's
neuroik.data module (mounted at /repo), so they are the training-time code paths.
"""
import json

import numpy as np

from neuroik import data as D

ACT = {"tanh": np.tanh, "relu": lambda z: np.maximum(z, 0), "silu": lambda z: z / (1 + np.exp(-z))}


class AnnIK:
    def __init__(self, weights_json):
        W = json.load(open(weights_json))
        self.exp = W["exp"]
        self.input_mode, self.output_mode = W["input_mode"], W["output_mode"]
        self.act = ACT[W["activation"]]
        self.x_mean, self.x_std = np.array(W["x_mean"]), np.array(W["x_std"])
        self.y_mean, self.y_std = np.array(W["y_mean"]), np.array(W["y_std"])
        self.layers = [(np.array(L["W"]), np.array(L["b"])) for L in W["layers"]]

    def __call__(self, T):
        """T: (N,4,4) desired poses in the robot base frame -> q (N,6) [rad]."""
        z = (D.pose_features(np.asarray(T), self.input_mode) - self.x_mean) / self.x_std
        for i, (Wi, bi) in enumerate(self.layers):
            z = z @ Wi.T + bi
            if i < len(self.layers) - 1:
                z = self.act(z)
        return D.decode_joints(z * self.y_std + self.y_mean, self.output_mode)
