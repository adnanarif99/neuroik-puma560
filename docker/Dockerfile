# NeuroIK ROS 2 Jazzy + Gazebo Harmonic image (headless, CPU only, arm64/amd64)
FROM ros:jazzy-ros-base
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-ros-gz \
      ros-jazzy-gz-ros2-control \
      ros-jazzy-ros2-controllers \
      ros-jazzy-controller-manager \
      ros-jazzy-robot-state-publisher \
      python3-numpy python3-yaml \
    && rm -rf /var/lib/apt/lists/*
# Optimised BLAS for the numpy ANN forward pass (the default is the slow reference BLAS)
RUN apt-get update && apt-get install -y --no-install-recommends libopenblas0-pthread \
    && rm -rf /var/lib/apt/lists/*
# Software rendering for headless Gazebo sensors (camera snapshots)
ENV LIBGL_ALWAYS_SOFTWARE=1 GZ_SIM_RENDER_ENGINE_SERVER_HEADLESS_RENDERING=1
WORKDIR /ws
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
