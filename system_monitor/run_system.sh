#!/bin/bash
set -eo pipefail
source /opt/ros/jazzy/setup.bash
source "$HOME/my_robot/ros2_21_tutorials-master/install/setup.bash"
exec python3 -u "$HOME/my_robot/system_monitor/system_node.py"
