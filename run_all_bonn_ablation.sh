#!/bin/bash
# =============================================================================
# Bonn数据集消融实验一键运行脚本
# 运行所有4个Bonn数据集的消融实验
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Bonn数据集列表
BONN_DATASETS=(
    "rgbd_bonn_crowd2"
    "rgbd_bonn_crowd3"
    "rgbd_bonn_moving_nonobstructing_box"
    "rgbd_bonn_moving_nonobstructing_box2"
)

# =============================================================================
# 主程序
# =============================================================================

echo "=============================================="
echo "  Bonn消融实验一键运行脚本"
echo "  $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="
echo ""
echo "将运行以下数据集的消融实验："
for ds in "${BONN_DATASETS[@]}"; do
    echo "  - ${ds}"
done
echo ""
echo "=============================================="
echo ""

# 逐个运行数据集
for dataset in "${BONN_DATASETS[@]}"; do
    echo ""
    echo ">>> 开始数据集: ${dataset}"
    echo ">>> $(date '+%Y-%m-%d %H:%M:%S')"
    echo ""

    "${SCRIPT_DIR}/run_ablation.sh" "${dataset}"

    echo ""
    echo ">>> 完成数据集: ${dataset}"
    echo ">>> $(date '+%Y-%m-%d %H:%M:%S')"
    echo ""
    echo "----------------------------------------------"
done

echo ""
echo "=============================================="
echo "  全部Bonn数据集消融实验完成!"
echo "  $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="
echo ""
echo "结果目录: ${SCRIPT_DIR}/output/ablation/"
echo ""
echo "运行评估: python3 ${SCRIPT_DIR}/evaluation/evaluate_ablation.py"
