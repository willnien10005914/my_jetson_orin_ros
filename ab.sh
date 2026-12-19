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
    "$0" backup-a
    git -C "$ROOT" fetch origin muse && git -C "$ROOT" checkout muse && git -C "$ROOT" pull --ff-only
    say "B synced: $(git -C "$ROOT" rev-parse --short HEAD)";;
  restore-a)
    [ -d "$A_DIR" ] || { say "no A backup"; exit 1; }
    rsync -a --exclude .git "$A_DIR/" "$ROOT/"; say "A restored (restart ROS to apply)";;
  restart-ros)
    systemctl --user restart web-rviz.service 2>/dev/null || pkill -f web_rviz.py || true
    say "ROS/web restart requested";;
  new-pinggy)
    pkill -f "free.pinggy.io" || true; sleep 2
    nohup bash "$HOME/humanlike/pinggy.sh" >"$ROOT/.pinggy.log" 2>&1 &
    for i in $(seq 1 30); do grep -Eo 'https://[a-z0-9.-]+\.run\.pinggy-free\.link' "$ROOT/.pinggy.log" | tail -1 && break; sleep 1; done;;
  pinggy-loop) while true; do sleep 3000; "$0" new-pinggy; done;; # 50min rotate
  *) echo "usage: $0 status|backup-a|sync-b|restore-a|restart-ros|new-pinggy|pinggy-loop"; exit 2;;
esac
