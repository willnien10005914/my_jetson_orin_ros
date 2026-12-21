#!/usr/bin/env bash
# Start the muse ROS stack on Jetson. Safe to re-run: already-running nodes are skipped.
# Does not start humanlike.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
LOGDIR="$ROOT/.runtime"
mkdir -p "$LOGDIR"

source /opt/ros/jazzy/setup.bash
source "$ROOT/ros2_21_tutorials-master/install/setup.bash"

already() { pgrep -f "$1" >/dev/null 2>&1; }

start_bg() {
  local name="$1" pattern="$2" cmd="$3"
  if already "$pattern"; then
    echo "[start] $name already running"
    return 0
  fi
  echo "[start] $name"
  nohup bash -lc "$cmd" >"$LOGDIR/${name}.log" 2>&1 &
}

start_bg webcam "topic_webcam_pub" \
  "source /opt/ros/jazzy/setup.bash; source '$ROOT/ros2_21_tutorials-master/install/setup.bash'; exec ros2 run learning_topic topic_webcam_pub"

echo "[start] waiting for /image_raw ..."
for i in $(seq 1 20); do
  if ros2 topic info /image_raw 2>/dev/null | grep -q "Publisher count: [1-9]"; then
    break
  fi
  sleep 0.5
done

start_bg camera_tune "camera_tune/camera_tune.py" "exec bash '$ROOT/camera_tune/run_camera.sh'"
start_bg system_monitor "system_monitor/system_node.py" "exec bash '$ROOT/system_monitor/run_system.sh'"
start_bg yolo "yolo_detect/yolo_node.py" "exec bash '$ROOT/yolo_detect/run_yolo.sh'"
start_bg detr "detr_detect/detr_node.py" "exec bash '$ROOT/detr_detect/run_detr.sh'"
start_bg depth "depth_estimate/depth_node.py" "exec bash '$ROOT/depth_estimate/run_depth.sh'"
start_bg colorize "colorize/colorize_node.py" "exec bash '$ROOT/colorize/run_colorize.sh'"
start_bg web_rviz "web_rviz/web_rviz.py" \
  "source /opt/ros/jazzy/setup.bash; source '$ROOT/ros2_21_tutorials-master/install/setup.bash'; exec python3 -u '$ROOT/web_rviz/web_rviz.py'"

sleep 2
echo
echo "Web RViz: http://127.0.0.1:8090"
hostname -I 2>/dev/null | awk '{print "LAN:     http://"$1":8090"}'
echo "Logs:    $LOGDIR"
echo "Stop:    bash $ROOT/stop_all.sh"
