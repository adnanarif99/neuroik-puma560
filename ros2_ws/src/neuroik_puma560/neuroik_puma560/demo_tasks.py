"""demo_tasks: send the NeuroIK benchmark tasks to ann_ik_node and record what Gazebo executes.

Tasks (same definitions as scripts/06_trajectories.py):
  p2p_A, p2p_B          point-to-point reaching (PoseStamped goals)
  line, circle, figure8 continuous Cartesian paths (PoseArray, 50 Hz waypoints)
Recorded per task (sim time): /joint_states, the commanded JointTrajectory, Gazebo link poses
(/gz_poses, bridged from gz Pose_V) and camera frames (/camera, if rendering works).
Output: <out_dir>/<task>.npz (+ desired poses), analysed on the host by scripts/08_analyze_gazebo.py.
"""
import os
import re
import subprocess
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from tf2_msgs.msg import TFMessage
from trajectory_msgs.msg import JointTrajectory

from neuroik import puma560 as P
from neuroik import trajectory as TR

JOINTS = [f"joint{i}" for i in range(1, 7)]


def T_to_pose(T):
    R = T[:3, :3]
    w = np.sqrt(max(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-3:
        x, y, z = (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)
    else:  # fall back to the largest diagonal element
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        v = np.zeros(3)
        v[i] = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) / 2
        v[j] = (R[j, i] + R[i, j]) / (4 * v[i])
        v[k] = (R[k, i] + R[i, k]) / (4 * v[i])
        w = (R[k, j] - R[j, k]) / (4 * v[i])
        x, y, z = v
    p = Pose()
    p.position.x, p.position.y, p.position.z = map(float, T[:3, 3])
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = map(float, (x, y, z, w))
    return p


class Demo(Node):
    def __init__(self):
        super().__init__("demo_tasks")
        self.declare_parameter("out_dir", "/repo/results/gazebo/run")
        self.declare_parameter("waypoint_dt", 0.02)
        self.declare_parameter("approach_time", 3.0)
        self.declare_parameter("p2p_duration", 3.0)
        self.declare_parameter("frame_period", 0.2)
        self.out = self.get_parameter("out_dir").value
        os.makedirs(self.out, exist_ok=True)
        self.pub_t = self.create_publisher(PoseStamped, "/neuroik/target_pose", 10)
        self.pub_p = self.create_publisher(PoseArray, "/neuroik/cartesian_path", 10)
        self.create_subscription(JointState, "/joint_states", self.on_js, 100)
        self.create_subscription(JointTrajectory, "/neuroik/commanded_trajectory", self.on_cmd, 10)
        self.create_subscription(TFMessage, "/gz_poses", self.on_gz, 100)
        self.create_subscription(Image, "/camera", self.on_img, 5)
        self.rec = False
        self.reset()
        self.last_frame_t = -1e9
        self.got_js = False
        self.gz_index = self.gz_entity_order()
        self.get_logger().info(f"gz pose entity order: {self.gz_index}")

    def gz_entity_order(self):
        """ros_gz_bridge drops entity names in Pose_V -> TFMessage (empty child_frame_id), so read
        the entity order once from Gazebo itself; the order of dynamic_pose/info is fixed."""
        out = subprocess.run(["gz", "topic", "-e", "-n", "1", "-t", "/world/neuroik/dynamic_pose/info"],
                             capture_output=True, text=True, timeout=30).stdout
        names = re.findall(r'^  name: "([^"]+)"', out, flags=re.M)
        return {n: i for i, n in enumerate(names)}

    def reset(self):
        self.js, self.gz, self.frames, self.frame_t, self.cmd = [], [], [], [], None

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_js(self, msg):
        self.got_js = True
        if not self.rec:
            return
        m = dict(zip(msg.name, msg.position))
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.js.append([t] + [m[j] for j in JOINTS])

    def on_cmd(self, msg):
        if self.rec:
            t0 = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.cmd = (t0, np.array([[p.time_from_start.sec + p.time_from_start.nanosec * 1e-9] + list(p.positions)
                                      for p in msg.points]))

    def on_gz(self, msg):
        if not self.rec or "link6" not in self.gz_index:
            return
        stamp = self.now()  # bridged transforms carry zero stamps; use sim-clock receipt time
        row = [stamp]
        for name in ("link6", "base_link"):
            i = self.gz_index.get(name)
            if i is None or i >= len(msg.transforms):
                row += [np.nan] * 7
                continue
            tr, q = msg.transforms[i].transform.translation, msg.transforms[i].transform.rotation
            row += [tr.x, tr.y, tr.z, q.x, q.y, q.z, q.w]
        self.gz.append(row)

    def on_img(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.rec and t - self.last_frame_t >= self.get_parameter("frame_period").value:
            self.last_frame_t = t
            self.frames.append(np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.width, -1)[..., :3].copy())
            self.frame_t.append(t)

    def wait_sim(self, seconds):
        t_end = self.now() + seconds
        while rclpy.ok() and self.now() < t_end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def run_task(self, name, T_des, kind):
        self.reset()
        self.rec = True
        self.wait_sim(0.3)
        t_send = self.now()
        if kind == "p2p":
            msg = PoseStamped()
            msg.header.frame_id, msg.header.stamp = "base_link", self.get_clock().now().to_msg()
            msg.pose = T_to_pose(T_des[0])
            self.pub_t.publish(msg)
            dur = self.get_parameter("p2p_duration").value + 1.5
        else:
            msg = PoseArray()
            msg.header.frame_id, msg.header.stamp = "base_link", self.get_clock().now().to_msg()
            msg.poses = [T_to_pose(T) for T in T_des]
            self.pub_p.publish(msg)
            dur = self.get_parameter("approach_time").value + self.get_parameter("waypoint_dt").value * len(T_des) + 1.5
        self.wait_sim(dur)
        self.rec = False
        if self.cmd is None:
            self.get_logger().error(f"{name}: no commanded trajectory received")
            return
        np.savez_compressed(os.path.join(self.out, f"{name}.npz"), T_des=T_des, kind=kind, t_send=t_send,
                            cmd_t0=self.cmd[0], cmd=self.cmd[1], js=np.array(self.js), gz=np.array(self.gz),
                            frames=np.array(self.frames) if self.frames else np.zeros((0, 1, 1, 3), np.uint8),
                            frame_t=np.array(self.frame_t))
        self.get_logger().info(f"{name}: saved {len(self.js)} joint states, {len(self.gz)} gz poses, "
                               f"{len(self.frames)} frames")

    def run(self):
        t_wall = time.time()
        while rclpy.ok() and not (self.got_js and self.pub_p.get_subscription_count() > 0
                                  and self.count_subscribers("/joint_trajectory_controller/joint_trajectory") > 0):
            rclpy.spin_once(self, timeout_sec=0.1)
            if time.time() - t_wall > 120:
                raise RuntimeError("controllers / ann_ik_node not ready after 120 s")
        self.wait_sim(1.0)
        qA = np.array([0.3, 0.6, -2.6, 0.4, 0.8, 0.2])
        qB = np.array([-0.5, 0.9, -2.9, -0.3, 0.6, -0.4])
        qC = np.array([0.1, 0.7, -2.7, 0.0, 0.9, 0.0])
        TA, TB, TC = P.fk(qA), P.fk(qB), P.fk(qC)
        self.run_task("p2p_A", TA[None], "p2p")
        self.run_task("p2p_B", TB[None], "p2p")
        self.run_task("line", TR.straight_line(TB, TA, 200), "path")
        self.run_task("circle", TR.circle(TC[:3, 3], 0.10, TC[:3, :3], 300, normal=(1, 0, 0)), "path")
        self.run_task("figure8", TR.figure_eight(TC[:3, 3], 0.12, TC[:3, :3], 400, tilt_deg=15), "path")
        self.get_logger().info("all tasks done")


def main():
    rclpy.init()
    node = Demo()
    node.run()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
