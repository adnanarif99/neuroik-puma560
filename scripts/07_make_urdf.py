"""Generate a PUMA 560 URDF from the DH table and verify it against the Python FK.

python scripts/07_make_urdf.py
Output: ros2_ws/src/neuroik_puma560/urdf/puma560.urdf (kinematic), puma560_gazebo.urdf (+ ros2_control),
        results/tables/urdf_validation.json

Construction (standard DH, A_i = Rz(q_i) Tz(d_i) Tx(a_i) Rx(alpha_i)): joint i rotates
about z of DH frame i-1; the constant part Tz(d_i) Tx(a_i) Rx(alpha_i) becomes the
<origin> of joint i+1 (xyz = (a_i, 0, d_i), rpy = (alpha_i, 0, 0)), and the last one
becomes a fixed 'tool' joint. Visuals are simple cylinders; masses follow Corke's
mdl_puma560 (link 1 inertia only about z); inertias are cylinder approximations, for
simulation stability only (they do not affect kinematics).
"""
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from neuroik import puma560 as P  # noqa: E402

MASS = [10.0, 17.4, 4.8, 0.82, 0.34, 0.09]  # link 1 mass not given by Corke; 10 kg placeholder for Gazebo
EFFORT = [97.6, 186.4, 89.4, 24.2, 20.1, 21.3]  # N m, rough PUMA 560 peak torques (sim limits only)
VEL = [8.0, 10.0, 10.0, 5.0, 5.0, 5.0]           # rad/s (sim limits only)
R_VIS = [0.08, 0.06, 0.05, 0.04, 0.035, 0.03]


def cyl_inertia(m, r, h):
    ixx = m * (3 * r ** 2 + h ** 2) / 12
    return ixx, ixx, m * r ** 2 / 2


def cylinder_visual(parent, xyz, rpy, r, length, color, name):
    for tag in ("visual", "collision"):
        el = ET.SubElement(parent, tag, name=f"{name}_{tag}")
        ET.SubElement(el, "origin", xyz=" ".join(f"{v:.6f}" for v in xyz), rpy=" ".join(f"{v:.6f}" for v in rpy))
        g = ET.SubElement(el, "geometry")
        ET.SubElement(g, "cylinder", radius=f"{r:.4f}", length=f"{max(length, 1e-3):.6f}")
        if tag == "visual":
            mat = ET.SubElement(el, "material", name=color)
            ET.SubElement(mat, "color", rgba={"grey": "0.6 0.6 0.65 1", "orange": "0.95 0.5 0.1 1"}[color])


robot = ET.Element("robot", name="puma560")
world = ET.SubElement(robot, "link", name="world")
base = ET.SubElement(robot, "link", name="base_link")  # = DH frame 0
cylinder_visual(base, (0, 0, -0.33), (0, 0, 0), 0.12, 0.66, "grey", "pedestal")  # visual pedestal below the shoulder
inert = ET.SubElement(base, "inertial")
ET.SubElement(inert, "mass", value="50.0")
ET.SubElement(inert, "inertia", ixx="5", iyy="5", izz="5", ixy="0", ixz="0", iyz="0")
ET.SubElement(inert, "origin", xyz="0 0 -0.33", rpy="0 0 0")
fj = ET.SubElement(robot, "joint", name="world_to_base", type="fixed")
ET.SubElement(fj, "parent", link="world"); ET.SubElement(fj, "child", link="base_link")
ET.SubElement(fj, "origin", xyz="0 0 0.66", rpy="0 0 0")  # shoulder 0.66 m above the floor in Gazebo

prev = "base_link"
prev_origin = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
for i in range(6):
    link = ET.SubElement(robot, "link", name=f"link{i + 1}")
    a, d, al = P.DH_A[i], P.DH_D[i], P.DH_ALPHA[i]
    # geometry in link frame (= DH frame i-1 rotated by q_i): segment d along z, then a along x
    if d > 0:
        cylinder_visual(link, (0, 0, d / 2), (0, 0, 0), R_VIS[i], d, "orange" if i % 2 else "grey", f"l{i + 1}d")
    if a > 0:
        cylinder_visual(link, (a / 2, 0, d), (0, np.pi / 2, 0), R_VIS[i], a, "orange" if i % 2 else "grey", f"l{i + 1}a")
    if d == 0 and a == 0:
        cylinder_visual(link, (0, 0, 0), (0, 0, 0), R_VIS[i], 2 * R_VIS[i], "grey", f"l{i + 1}j")
    h = max(abs(a) + abs(d), 0.05)
    ixx, iyy, izz = cyl_inertia(MASS[i], R_VIS[i], h)
    inert = ET.SubElement(link, "inertial")
    ET.SubElement(inert, "origin", xyz=f"{a / 2:.6f} 0 {d / 2:.6f}", rpy="0 0 0")
    ET.SubElement(inert, "mass", value=f"{MASS[i]}")
    ET.SubElement(inert, "inertia", ixx=f"{ixx:.6e}", iyy=f"{iyy:.6e}", izz=f"{izz:.6e}", ixy="0", ixz="0", iyz="0")

    j = ET.SubElement(robot, "joint", name=f"joint{i + 1}", type="revolute")
    ET.SubElement(j, "parent", link=prev); ET.SubElement(j, "child", link=f"link{i + 1}")
    ET.SubElement(j, "origin", xyz=" ".join(f"{v:.6f}" for v in prev_origin[0]),
                  rpy=" ".join(f"{v:.9f}" for v in prev_origin[1]))
    ET.SubElement(j, "axis", xyz="0 0 1")
    ET.SubElement(j, "limit", lower=f"{P.QLIM[i, 0]:.6f}", upper=f"{P.QLIM[i, 1]:.6f}",
                  effort=f"{EFFORT[i]}", velocity=f"{VEL[i]}")
    ET.SubElement(j, "dynamics", damping="0.5", friction="0.0")
    prev = f"link{i + 1}"
    prev_origin = ((a, 0.0, d), (al, 0.0, 0.0))

tool = ET.SubElement(robot, "link", name="tool0")
tj = ET.SubElement(robot, "joint", name="tool_joint", type="fixed")
ET.SubElement(tj, "parent", link=prev); ET.SubElement(tj, "child", link="tool0")
ET.SubElement(tj, "origin", xyz=" ".join(f"{v:.6f}" for v in prev_origin[0]),
              rpy=" ".join(f"{v:.9f}" for v in prev_origin[1]))

ET.indent(robot)
kin_xml = ET.tostring(robot, encoding="unicode")

# Gazebo variant: same kinematics + ros2_control (position command interface) + gz_ros2_control plugin.
# __CONTROLLERS_YAML__ is replaced at launch time with the installed controllers.yaml path.
gz_robot = ET.fromstring(kin_xml)
rc = ET.SubElement(gz_robot, "ros2_control", name="GazeboSimSystem", type="system")
hw = ET.SubElement(rc, "hardware")
ET.SubElement(hw, "plugin").text = "gz_ros2_control/GazeboSimSystem"
for i in range(6):
    jn = ET.SubElement(rc, "joint", name=f"joint{i + 1}")
    ci = ET.SubElement(jn, "command_interface", name="position")
    ET.SubElement(ci, "param", name="min").text = f"{P.QLIM[i, 0]:.6f}"
    ET.SubElement(ci, "param", name="max").text = f"{P.QLIM[i, 1]:.6f}"
    si = ET.SubElement(jn, "state_interface", name="position")
    ET.SubElement(si, "param", name="initial_value").text = f"{P.QN[i]:.6f}"
    ET.SubElement(jn, "state_interface", name="velocity")
gz = ET.SubElement(gz_robot, "gazebo")
pl = ET.SubElement(gz, "plugin", filename="gz_ros2_control-system", name="gz_ros2_control::GazeboSimROS2ControlPlugin")
ET.SubElement(pl, "parameters").text = "__CONTROLLERS_YAML__"
ET.indent(gz_robot)
out_dir = os.path.join(ROOT, "ros2_ws", "src", "neuroik_puma560", "urdf")
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, "puma560.urdf")
ET.ElementTree(robot).write(path, xml_declaration=True, encoding="utf-8")
ET.ElementTree(gz_robot).write(os.path.join(out_dir, "puma560_gazebo.urdf"), xml_declaration=True, encoding="utf-8")


# --- independent URDF FK (parses the written file) ---------------------------------------
def rpy_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def urdf_fk(path, q, start="base_link", end="tool0"):
    joints = {j.find("child").get("link"): j for j in ET.parse(path).getroot().findall("joint")}
    chain, link = [], end
    while link != start:
        j = joints[link]; chain.append(j); link = j.find("parent").get("link")
    T = np.eye(4); k = 0
    for j in reversed(chain):
        o = j.find("origin")
        xyz = np.array([float(v) for v in o.get("xyz").split()])
        rpy = [float(v) for v in o.get("rpy").split()]
        A = np.eye(4); A[:3, :3] = rpy_mat(*rpy); A[:3, 3] = xyz
        T = T @ A
        if j.get("type") == "revolute":
            ax = np.array([float(v) for v in j.find("axis").get("xyz").split()])
            assert np.allclose(ax, [0, 0, 1])
            c, s = np.cos(q[k]), np.sin(q[k])
            R = np.eye(4); R[:2, :2] = [[c, -s], [s, c]]
            T = T @ R; k += 1
    return T


rng = np.random.default_rng(0)
qs = rng.uniform(P.QLIM[:, 0], P.QLIM[:, 1], size=(2000, 6))
err = max(np.abs(urdf_fk(path, q) - P.fk(q)).max() for q in qs)
err_gz = max(np.abs(urdf_fk(os.path.join(out_dir, "puma560_gazebo.urdf"), q) - P.fk(q)).max() for q in qs[:500])
err = max(err, err_gz)
res = {"urdf": os.path.relpath(path, ROOT), "n_random_configs": 2000, "max_abs_diff_T_urdf_vs_dh": float(err),
       "pass": bool(err < 1e-6)}
os.makedirs(os.path.join(ROOT, "results", "tables"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, "results", "tables", "urdf_validation.json"), "w"), indent=2)
print(json.dumps(res))
sys.exit(0 if res["pass"] else 1)
