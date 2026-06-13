#!/usr/bin/env bash
set -e

if [ -z "$1" ]; then
  echo "Usage: ./run_frame.sh <frame_number>"
  echo "Example: ./run_frame.sh 201"
  exit 1
fi

FRAME=$(printf "%06d" "$1")

python visualize_txt_bboxes_open3d.py \
  --kitti_root ./kitti \
  --dump_dir ./bbox_dumps \
  --frame "$FRAME" \
  --split training \
  --score_thresh 0.2 \
  --use_velodyne_depth
