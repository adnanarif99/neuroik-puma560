"""Regression tests for feature encoding / angle decoding.  Run: python tests/test_data.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from neuroik import data as D  # noqa: E402
from neuroik import puma560 as P  # noqa: E402

d = np.deg2rad
# (input deg, expected deg) per joint: values just past a limit must stay near it, not jump 360 deg
x = d(np.array([[160.2, 200, -200, 171.3, 0, 0], [-160.3, -160, 100, -188.7, 0, 179], [0, -50, 50, -120, 0, -179]]))
e = d(np.array([[160.2, 200, -200, 171.3, 0, 0], [-160.3, 200, -260, 171.3, 0, 179], [0, -50, 50, -120, 0, -179]]))
assert np.allclose(D.to_sampling_range(x), e), np.rad2deg(D.to_sampling_range(x))
g = D.generate(50000, 0)
q = g["q"]
assert np.abs(D.decode_joints(D.joint_targets(q, "sincos"), "sincos") - q).max() < 1e-12
assert np.all(P.branch_labels(q) == np.array(D.DEFAULT_BRANCH))
for mode, n in (("xyz_rpy", 6), ("xyz_6d", 9), ("xyz_rot", 12)):
    assert D.pose_features(g["T"], mode).shape == (len(q), n)
print("test_data: all checks passed")
