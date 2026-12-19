#!/usr/bin/env bash
# A/B for Jetson Orin ROS. A = real-machine snapshot, B = muse branch.
# Run on Jetson. Never deletes A. Pinggy free link ~60min: rotate at 50min.
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
A_DIR="${JETSON_A_DIR:-$HOME/jetson-ros-A}"
LOG="$ROOT/.ab.log"
say(){ echo "[ab] $*" | tee -a "$LOG"; }
case "${1:-status}" in
  status) say "root=$ROOT branch=$(git -C "$ROOT" branch --show-current 2>/dev/null) head=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null) A=$([ -d "$A_DIR" ] && echo present || echo missing)";;
  backup-a)
    [ -d "$A_DIR" ] && { say "A already exists, keeping it"; exit 0; }
    mkdir -p "$A_DIR"; rsync -a --exclude .git --exclude __pycache__ "$ROOT/" "$A_DIR/"
    git -C "$ROOT" tag -f jetson-A-real-machine 2>/dev/null || true
    say "A backed up to $A_DIR";;
  sync-b)
    bash "$ROOT/ab.sh" backup-a
    git -C "$ROOT" fetch origin muse && git -C "$ROOT" checkout muse && git -C "$ROOT" pull --ff-only
    say "B synced: $(git -C "$ROOT" rev-parse --short HEAD)";;
  restore-a)
    [ -d "$A_DIR" ] || { say "no A backup"; exit 1; }
    rsync -a --exclude .git "$A_DIR/" "$ROOT/"; say "A restored - now restart web_rviz, camera_tune, detr, yolo_detect, depth_estimate and colorize (bash colorize/run_colorize.sh if no service), then check /api/ab";;
  restart-ros)
    for svc in web-rviz camera-tune detr-detect yolo-detect depth-estimate colorize; do systemctl --user restart "$svc.service" 2>/dev/null && say "restarted $svc" || say "no $svc.service (start manually, NOT humanlike)"; done;;
  new-pinggy)
    say "Pinggy is opened by the operator separately; not touching humanlike";;
  pinggy-loop) while true; do sleep 3000; bash "$ROOT/ab.sh" new-pinggy; done;; # 50min rotate
  *) echo "usage: $0 status|backup-a|sync-b|restore-a|restart-ros|new-pinggy|pinggy-loop"; exit 2;;
esac
