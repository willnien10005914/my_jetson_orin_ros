#!/usr/bin/env bash
# Fetch Zhang et al. ECCV16 colorization weights (~130 MB) into
# colorize/models/. Run once on the Jetson; weights are gitignored.
# Check free disk/memory first; do not run while memory is tight.
set -eo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)/models"
mkdir -p "$DIR"
cd "$DIR"
[ -f colorization_deploy_v2.prototxt ] || curl -fL -o colorization_deploy_v2.prototxt \
  https://raw.githubusercontent.com/richzhang/colorization/master/colorization/models/colorization_deploy_v2.prototxt
[ -f pts_in_hull.npy ] || curl -fL -o pts_in_hull.npy \
  https://raw.githubusercontent.com/richzhang/colorization/master/colorization/resources/pts_in_hull.npy
[ -f colorization_release_v2.caffemodel ] || curl -fL -o colorization_release_v2.caffemodel \
  http://eecs.berkeley.edu/~rich.zhang/projects/2016_colorization/files/demo_v2/colorization_release_v2.caffemodel
ls -lh "$DIR"
echo "colorize model ready in $DIR"
