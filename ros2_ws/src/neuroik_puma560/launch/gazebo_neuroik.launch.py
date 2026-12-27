"""Headless Gazebo Harmonic + ros2_control + ANN IK node for the PUMA 560.

ros2 launch neuroik_puma560 gazebo_neuroik.launch.py [weights:=<json>] [refine:=false]
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, RegisterEventHandler, SetEnvironmentVariable
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("neuroik_puma560")
    ctrl = os.path.join(share, "config", "controllers.yaml")
    urdf = open(os.path.join(share, "urdf", "puma560_gazebo.urdf")).read().replace("__CONTROLLERS_YAML__", ctrl)
    world = os.path.join(share, "worlds", "neuroik.sdf")
    sim = {"use_sim_time": True}

    gz = ExecuteProcess(cmd=["gz", "sim", "-s", "-r", "-v", "3", "--headless-rendering", world], output="screen")
    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher",
               parameters=[{"robot_description": urdf}, sim], output="screen")
    spawn = Node(package="ros_gz_sim", executable="create", output="screen",
                 arguments=["-world", "neuroik", "-topic", "robot_description", "-name", "puma560"])
    bridge = Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen", parameters=[sim],
                  arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
                             "/world/neuroik/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
                             "/camera@sensor_msgs/msg/Image[gz.msgs.Image"],
                  remappings=[("/world/neuroik/dynamic_pose/info", "/gz_poses")])
    jsb = Node(package="controller_manager", executable="spawner", parameters=[sim],
               arguments=["joint_state_broadcaster", "--controller-manager-timeout", "120"])
    jtc = Node(package="controller_manager", executable="spawner", parameters=[sim],
               arguments=["joint_trajectory_controller", "--controller-manager-timeout", "120"])
    ik = Node(package="neuroik_puma560", executable="ann_ik_node", output="screen",
              parameters=[sim, {"weights": LaunchConfiguration("weights"), "refine": LaunchConfiguration("refine")}])
    return LaunchDescription([
        DeclareLaunchArgument("weights", default_value="/repo/matlab/data/ann_weights_E5_xyz_6d_sincos_1M_w512.json"),
        DeclareLaunchArgument("refine", default_value="false"),
        SetEnvironmentVariable("GZ_SIM_SYSTEM_PLUGIN_PATH", "/opt/ros/jazzy/lib"),
        gz, rsp, spawn, bridge, ik,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[jsb, jtc])),
    ])
