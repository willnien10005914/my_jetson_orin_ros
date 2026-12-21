#!/usr/bin/env bash
# Stop the muse ROS stack and release camera, GPU, port 8090, and Pinggy.
# Does not stop humanlike services.
# Avoid nounset: the fallback below sources ROS 2 setup.bash.
set -o pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"

stop_pat() {
  local name="$1" pattern="$2"
  if pgrep -f "$pattern" >/dev/null 2>&1; then
    echo "[stop] $name"
    pkill -f "$pattern" || true
  else
    echo "[stop] $name not running"
  fi
}

stop_pat web_rviz "web_rviz/web_rviz.py"
stop_pat yolo "yolo_detect/yolo_node.py"
stop_pat detr "detr_detect/detr_node.py"
stop_pat depth "depth_estimate/depth_node.py"
stop_pat colorize "colorize/colorize_node.py"
stop_pat camera_tune "camera_tune/camera_tune.py"
stop_pat system_monitor "system_monitor/system_node.py"
stop_pat webcam "topic_webcam_pub"
# Only the 8090 tunnel. Do not kill humanlike Pinggy on 8080.
if pgrep -af 'pinggy|free.pinggy' | grep -E '8090' >/dev/null 2>&1; then
  echo "[stop] pinggy_8090"
  pgrep -af 'pinggy|free.pinggy' | grep -E '8090' | awk '{print $1}' | xargs -r kill || true
else
  echo "[stop] pinggy_8090 not running"
fi

sleep 1
# leftover camera holders
if command -v fuser >/dev/null 2>&1; then
  fuser -k /dev/video0 >/dev/null 2>&1 || true
fi

if command -v ros2 >/dev/null 2>&1; then
  ros2 daemon stop >/dev/null 2>&1 || true
else
  bash -lc 'source /opt/ros/jazzy/setup.bash; ros2 daemon stop' >/dev/null 2>&1 || true
fi

echo
echo "=== leftover processes ==="
pgrep -af 'web_rviz.py|yolo_node.py|detr_node.py|depth_node.py|colorize_node.py|camera_tune.py|system_node.py|topic_webcam_pub' || echo "(none)"
pgrep -af 'pinggy|free.pinggy' | grep 8090 || echo "pinggy 8090 (none)"
echo "=== port 8090 ==="
ss -lntp 2>/dev/null | grep 8090 || echo "(free)"
echo "=== /dev/video0 ==="
fuser -v /dev/video0 2>&1 || echo "(free)"
echo "=== GPU memory (optional) ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv || true
else
  echo "nvidia-smi not available; check tegrastats or jtop if needed"
fi
echo
echo "humanlike was left untouched."
