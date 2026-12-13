#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"
PAPER_CONDA="${PAPER_CONDA:-/home/ohh/anaconda3/envs/slam}"
export PYTHONPATH="$PROJECT_ROOT/dg_yolo/.cache/slam_export_deps:$PROJECT_ROOT/dg_yolo${PYTHONPATH:+:$PYTHONPATH}"
export YOLO_CONFIG_DIR="$PROJECT_ROOT/dg_yolo/.ultralytics"
export YOLO_AUTOINSTALL=false
export LD_LIBRARY_PATH="$PAPER_CONDA/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$PAPER_CONDA/lib/libstdc++.so.6:$PAPER_CONDA/lib/libjpeg.so.8"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MPLCONFIGDIR="$PROJECT_ROOT/dg_yolo/.cache/matplotlib"
exec "$PAPER_CONDA/bin/python" dg_yolo/val.py \
  --weights runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt \
  --baseline-weights yolo11n.pt \
  --data configs/data-paper-local.yaml \
  --class-names person \
  --imgsz 640 --batch 4 --device 0 --workers 2 \
  --conf 0.001 --iou 0.7 --fixed-conf 0.25 --max-det 300 \
  --warmup 30 --benchmark-runs 100 \
  --skip-profile --skip-benchmark \
  --project "$PROJECT_ROOT/output/yolo11n_experiment" --name person_reference \
  "$@"
