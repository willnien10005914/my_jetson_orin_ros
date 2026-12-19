#!/bin/bash
set -eo pipefail
source /opt/ros/jazzy/setup.bash
source "$HOME/my_robot/ros2_21_tutorials-master/install/setup.bash"
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export HF_HUB_DISABLE_TELEMETRY=1
exec "$HOME/my_robot/.venv/bin/python" "$HOME/my_robot/depth_estimate/depth_node.py"
