# ROS2 Humble (the ROS release on JetPack 6). Built and run on arm64 and x86_64 CPUs; this is not
# an L4T image and it has not been run on a Jetson.
FROM ros:humble-ros-base

ARG ORT_VERSION=1.19.2
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-humble-rclcpp-components ros-humble-vision-msgs ros-humble-rosbag2 \
      libopencv-dev python3-numpy python3-scipy python3-prometheus-client curl \
    && rm -rf /var/lib/apt/lists/*
RUN arch=$(dpkg --print-architecture) && case "$arch" in arm64) o=aarch64 ;; *) o=x64 ;; esac \
    && curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-${o}-${ORT_VERSION}.tgz" \
       | tar -xz -C /opt \
    && mv "/opt/onnxruntime-linux-${o}-${ORT_VERSION}" /opt/onnxruntime

WORKDIR /ws
COPY cpp /ws/cpp
COPY ros2/camlidar_ros /ws/src/camlidar_ros
RUN . /opt/ros/humble/setup.sh \
    && colcon build --executor sequential --cmake-args -DTRACKER_CORE_DIR=/ws/cpp
COPY src/camlidar /ws/python/camlidar
COPY scripts/eval_ros.py /ws/scripts/eval_ros.py
COPY baselines /ws/baselines
COPY ros2/run_replay.sh ros2/ci_replay.sh /ws/

ENV PYTHONPATH=/ws/python
ENV LD_LIBRARY_PATH=/opt/onnxruntime/lib
