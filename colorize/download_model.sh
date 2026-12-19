#!/usr/bin/env bash
# Fetch Zhang et al. ECCV16 colorization weights (~123 MB) into
# colorize/models/. Run once on the Jetson; weights are gitignored.
# Check free disk/memory first; do not run while memory is tight.
# Original Berkeley and master-branch URLs now return 404. The caffe
# branch still hosts the prototxt and cluster centers; the caffemodel
# is the LearnOpenCV release mirror of the same Zhang weights.
set -eo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)/models"
mkdir -p "$DIR"
cd "$DIR"
[ -f colorization_deploy_v2.prototxt ] || curl -fL -o colorization_deploy_v2.prototxt \
  https://raw.githubusercontent.com/richzhang/colorization/caffe/colorization/models/colorization_deploy_v2.prototxt
[ -f pts_in_hull.npy ] || curl -fL -o pts_in_hull.npy \
  https://raw.githubusercontent.com/richzhang/colorization/caffe/colorization/resources/pts_in_hull.npy
[ -f colorization_release_v2.caffemodel ] || curl -fL -o colorization_release_v2.caffemodel \
  https://github.com/spmallick/learnopencv/releases/download/Colorization/colorization_release_v2.caffemodel
echo "f5af1e602646328c792e1094f9876fe9cd4c09ac46fa886e5708a1abc89137b1  colorization_release_v2.caffemodel" | sha256sum -c -
ls -lh "$DIR"
echo "colorize model ready in $DIR"
