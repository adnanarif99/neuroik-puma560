"""ann_ik_node: Cartesian targets -> ANN inverse kinematics -> joint trajectory for ros2_control.

Subscriptions
  /neuroik/target_pose     geometry_msgs/PoseStamped  point-to-point goal (base_link frame)
  /neuroik/cartesian_path  geometry_msgs/PoseArray    waypoints sampled every `waypoint_dt` s
  /joint_states            sensor_msgs/JointState
Publications
  /joint_trajectory_controller/joint_trajectory  trajectory_msgs/JointTrajectory
  /neuroik/commanded_trajectory                   copy of what was sent (for logging)
Every joint target comes from ANN inference. With refine:=true the ANN output is used as
the seed of LM refinement (the "hybrid" extension); it is off by default and logged.
"""
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseArray, PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from neuroik import puma560 as P
from neuroik.ik_numerical import ik_dls

from .ann_ik import AnnIK

JOINTS = [f"joint{i}" for i in range(1, 7)]


def pose_to_T(p):
    x, y, z, w = p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = [p.position.x, p.position.y, p.position.z]
    return T


def dur(t):
    return Duration(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)))


class AnnIkNode(Node):
    def __init__(self):
        super().__init__("ann_ik_node")
        self.declare_parameter("weights", "/repo/matlab/data/ann_weights_E5_xyz_6d_sincos_1M_w512.json")
        self.declare_parameter("waypoint_dt", 0.02)
        self.declare_parameter("approach_time", 3.0)
        self.declare_parameter("p2p_duration", 3.0)
        self.declare_parameter("refine", False)
        self.ik = AnnIK(self.get_parameter("weights").value)
        self.q_now = None
        self.pub = self.create_publisher(JointTrajectory, "/joint_trajectory_controller/joint_trajectory", 10)
        self.pub_log = self.create_publisher(JointTrajectory, "/neuroik/commanded_trajectory", 10)
        self.create_subscription(JointState, "/joint_states", self.on_js, 50)
        self.create_subscription(PoseStamped, "/neuroik/target_pose", self.on_target, 10)
        self.create_subscription(PoseArray, "/neuroik/cartesian_path", self.on_path, 10)
        self.get_logger().info(f"ANN IK ready: model={self.ik.exp} in={self.ik.input_mode} "
                               f"out={self.ik.output_mode} refine={self.get_parameter('refine').value}")

    def on_js(self, msg):
        m = dict(zip(msg.name, msg.position))
        if all(j in m for j in JOINTS):
            self.q_now = np.array([m[j] for j in JOINTS])

    def solve(self, T):
        t0 = time.perf_counter()
        q = self.ik(T)
        t_ann = time.perf_counter() - t0
        if self.get_parameter("refine").value:
            q = ik_dls(T, q)["q"]
        q = np.clip(q, P.QLIM[:, 0], P.QLIM[:, 1])  # never command beyond the mechanical limits
        Tq = P.fk(q)
        pe = 1e3 * np.linalg.norm(Tq[:, :3, 3] - T[:, :3, 3], axis=1)
        self.get_logger().info(f"IK for {len(T)} pose(s): ANN {1e6 * t_ann / len(T):.1f} us/pose, "
                               f"commanded-pose FK error mean {pe.mean():.2f} mm max {pe.max():.2f} mm")
        return q

    def send(self, q, times):
        msg = JointTrajectory()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = JOINTS
        for qi, ti in zip(q, times):
            msg.points.append(JointTrajectoryPoint(positions=[float(v) for v in qi], time_from_start=dur(ti)))
        self.pub.publish(msg)
        self.pub_log.publish(msg)

    def on_target(self, msg):
        q = self.solve(pose_to_T(msg.pose)[None])
        self.send(q, [self.get_parameter("p2p_duration").value])

    def on_path(self, msg):
        T = np.stack([pose_to_T(p) for p in msg.poses])
        q = self.solve(T)
        dt, ta = self.get_parameter("waypoint_dt").value, self.get_parameter("approach_time").value
        self.send(q, ta + dt * np.arange(len(q)))


def main():
    rclpy.init()
    rclpy.spin(AnnIkNode())


if __name__ == "__main__":
    main()
