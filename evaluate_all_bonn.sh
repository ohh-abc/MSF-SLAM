#!/bin/bash
# =============================================================================
# Bonn消融实验一键评估脚本
# =============================================================================

cd "$(dirname "$0")"

BONN_DATASETS=(
    "rgbd_bonn_crowd2"
    "rgbd_bonn_crowd3"
    "rgbd_bonn_moving_nonobstructing_box"
    "rgbd_bonn_moving_nonobstructing_box2"
)

echo "=============================================="
echo "  Bonn消融实验评估"
echo "  $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="
echo ""

for dataset in "${BONN_DATASETS[@]}"; do
    echo ">>> 评估: ${dataset}"
    echo "----------------------------------------------"
    python3 evaluation/evaluate_ablation.py --dataset "${dataset}"
    echo ""
done

echo "=============================================="
echo "  全部评估完成!"
echo "=============================================="
