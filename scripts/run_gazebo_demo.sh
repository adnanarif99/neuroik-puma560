#!/bin/bash
# Run the NeuroIK Gazebo benchmark in Docker (headless). Usage:
#   scripts/run_gazebo_demo.sh <run_name> [refine=false|true] [weights_json_in_repo]
# Requires the image:  docker build -t neuroik-ros:jazzy docker/
set -euo pipefail
RUN=${1:-run_ann}; REFINE=${2:-false}
W=${3:-matlab/data/ann_weights_E5_xyz_6d_sincos_1M_w512.json}
export PATH=/Applications/Docker.app/Contents/Resources/bin:$PATH
R="$(cd "$(dirname "$0")/.." && pwd)"
NAME=neuroik_sim_$RUN
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run --rm -v "$R":/repo -v "$R/ros2_ws":/ws neuroik-ros:jazzy bash -c "cd /ws && colcon build --symlink-install >/dev/null"
docker run -d --name "$NAME" -v "$R":/repo -v "$R/ros2_ws":/ws neuroik-ros:jazzy \
  ros2 launch neuroik_puma560 gazebo_neuroik.launch.py refine:=$REFINE weights:=/repo/$W >/dev/null
for i in $(seq 1 60); do
  docker logs "$NAME" 2>&1 | grep -q "Configured and activated joint_state_broadcaster" && break; sleep 2
done
sleep 3
docker exec "$NAME" bash -c "source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash && export PYTHONPATH=/repo:\$PYTHONPATH && \
  ros2 run neuroik_puma560 demo_tasks --ros-args -p use_sim_time:=true -p out_dir:=/repo/results/gazebo/$RUN"
mkdir -p "$R/results/gazebo/$RUN"
docker logs "$NAME" > "$R/results/gazebo/$RUN/sim_container.log" 2>&1
docker rm -f "$NAME" >/dev/null
python3 "$R/scripts/08_analyze_gazebo.py" --run "results/gazebo/$RUN"
