#!/bin/bash
# =============================================================================
# 消融实验批量运行脚本
# Ablation Study Batch Runner
#
# 使用方式:
#   ./run_ablation.sh <DATASET_NAME>
#   例如: ./run_ablation.sh rgbd_bonn_crowd2
#
# 实验设计：3个策略 x 2种状态 = 6组实验
#   - Mask细化（形态学处理）
#   - 自适应金字塔层数
#   - 前后向一致性检查
# =============================================================================

set -e  # 遇到错误立即退出

# ===== 配置参数 =====
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_TEMPLATE="${SCRIPT_DIR}/config/dense_mapping_config_template.yaml"
CONFIG_FILE="${SCRIPT_DIR}/config/dense_mapping_config.yaml"
CONFIG_BACKUP="${SCRIPT_DIR}/config/dense_mapping_config.yaml.bak"

# 数据集配置（通过命令行参数指定）
DATASET_NAME="${1:-rgbd_bonn_crowd2}"  # 默认值: rgbd_bonn_crowd2
DATASET_PATH="/home/ohh/MSF-SLAM_base/dataset/${DATASET_NAME}"
ASSOCIATION_FILE="${DATASET_PATH}/associations.txt"
GT_FILE="${DATASET_PATH}/groundtruth.txt"

# SLAM可执行文件
SLAM_EXE="${SCRIPT_DIR}/Examples/RGB-D/rgbd_tum"
VOC_FILE="${SCRIPT_DIR}/Vocabulary/ORBvoc.txt"
CAMERA_CONFIG="${SCRIPT_DIR}/Examples/RGB-D/Bonn.yaml"

# 输出目录（按数据集分类）
OUTPUT_BASE="${SCRIPT_DIR}/output/ablation/${DATASET_NAME}"

# =============================================================================
# 实验组合定义
# =============================================================================
# 格式: EXP_NAME|MORPHOLOGY|ADAPTIVE_PYRAMID|FB_CHECK
# 每个开关: 1=启用, 0=禁用

declare -a EXPERIMENTS=(
    "Ablation_001|1|0|0  # morphology only"
    "Ablation_010|0|1|0  # adaptive pyramid only"
    "Ablation_011|1|1|0  # morphology + adaptive pyramid"
    "Ablation_100|0|0|1  # fb_check only"
    "Ablation_101|1|0|1  # morphology + fb_check"
    "Ablation_110|0|1|1  # adaptive pyramid + fb_check"
    # "Ablation_000|0|0|0  # all off (SKIPPED - has data)"
    # "Ablation_111|1|1|1  # all on (SKIPPED - has data)"
)

# =============================================================================
# 函数定义
# =============================================================================

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

run_experiment() {
    local exp_name=$1
    local morphology=$2
    local adaptive_pyramid=$3
    local fb_check=$4

    local output_dir="${OUTPUT_BASE}/${exp_name}"
    local timestamp=$(date '+%Y%m%d_%H%M%S')

    log "=========================================="
    log "Running: ${exp_name}"
    log "  morphology_refine: ${morphology}"
    log "  adaptive_pyramid:  ${adaptive_pyramid}"
    log "  fb_check:         ${fb_check}"
    log "=========================================="

    # 创建输出目录
    mkdir -p "${output_dir}"

    # 修改配置文件
    backup_config

    cat > "${CONFIG_FILE}" << EOF
%YAML:1.0

# =============================================
# 稠密建图配置文件 (DenseMapper Config)
# 修改后无需重新编译，重新运行即可生效
# =============================================

# ===== 基础参数 =====
DenseMapping.voxel_resolution: 0.002    # 体素分辨率（米），0.005=5mm, 0.01=10mm, 0.02=20mm, 0.03=30mm
DenseMapping.min_depth: 0.3             # 最小深度（米）
DenseMapping.max_depth: 5.0             # 最大深度（米）
DenseMapping.downsample_step: 1         # 降采样步长（像素），1=每个像素都参与，2=隔一个像素采样
DenseMapping.enable_dynamic_filtering: 1  # 动态过滤开关，1=启用，0=禁用
DenseMapping.enable_voxelization: 0     # 体素化开关，1=启用体素融合，0=直接累积原始点云
DenseMapping.verbose: 0                 # 调试输出，1=启用，0=禁用

# ===== 几何深度残差参数 (公式14-15) =====
DenseMapping.noise_coefficient_kn: 0.001         # 传感器噪声系数 k_n
DenseMapping.geometric_weight_alpha: 0.6         # 几何-语义平衡因子 α
DenseMapping.geometric_residual_threshold: 0.05  # 几何残差安全阈值（米）

# ===== TSDF融合参数 (公式17) =====
DenseMapping.tsdf_truncation: 0.04      # TSDF截断距离（米）
DenseMapping.max_weight_wmax: 10.0      # 单次观测最大权重上限
DenseMapping.weight_threshold: 100.0    # 累积权重阈值
DenseMapping.psi_threshold: 0.3         # Ψ函数阈值

# ===== 时空置信度参数 (公式18) =====
DenseMapping.confidence_reward: 0.1     # 置信度奖励
DenseMapping.confidence_punish: 0.3     # 置信度惩罚
DenseMapping.survive_threshold: 0.3     # 生存阈值
DenseMapping.initial_confidence: 0.5    # 初始置信度

# ===== 统计滤波参数 (公式19-20) =====
DenseMapping.enable_statistical_filter: 1  # 统计滤波开关，1=启用，0=禁用
DenseMapping.sor_k_neighbors: 50           # SOR邻域点数
DenseMapping.sor_beta: 1.0                 # 标准差倍率因子

# ===== 多视图几何参数 =====
DenseMapping.min_covisible_keyframes: 2    # 最少共视关键帧数
DenseMapping.reference_keyframe_count: 3   # 参考关键帧数量

# ===== 语义掩膜参数 =====
DenseMapping.mask_dilation_size: 2         # 掩膜膨胀大小（减小，避免把静态边界过度过滤）
DenseMapping.temporal_mask_history: 3      # 时序掩膜历史帧数（减小，减少长时误删）

# ===== 深度图参数 =====
DenseMapping.depth_map_factor: 5000.0      # 深度图缩放因子（TUM数据集通常为5000）
DenseMapping.depth_range_max: 6.0          # 深度最大范围（米）

# =============================================
# 消融实验配置 (Ablation Study Config)
# 用于控制 Mask细化、自适应金字塔、前后向一致性检查 的开关
# =============================================
Ablation.morphology_refine: ${morphology}   # Mask细化（形态学处理）：true=启用，false=禁用
Ablation.adaptive_pyramid: ${adaptive_pyramid}    # 自适应金字塔层数：true=启用，false=固定层数
Ablation.fb_check: ${fb_check}           # 前后向一致性检查：true=启用，false=禁用
EOF

    # 切换到项目目录运行SLAM
    cd "${SCRIPT_DIR}"

    # 运行SLAM（假设有现成的可执行文件）
    # rgbd_tum 硬编码输出 CameraTrajectory.txt 到当前目录
    # 所以需要在输出目录内运行 SLAM
    if [ -f "${SLAM_EXE}" ]; then
        log "Running SLAM..."
        cd "${output_dir}"
        "${SLAM_EXE}" "${VOC_FILE}" "${CAMERA_CONFIG}" \
            "${DATASET_PATH}" "${ASSOCIATION_FILE}" || true
        cd "${SCRIPT_DIR}"
    else
        log "WARNING: SLAM executable not found at ${SLAM_EXE}"
        log "Please compile the project first or update SLAM_EXE path"
        # 创建空结果文件以便评估脚本能运行
        touch "${output_dir}/CameraTrajectory.txt"
    fi

    # 恢复原始配置
    restore_config

    log "Completed: ${exp_name}"
    log ""
}

backup_config() {
    if [ -f "${CONFIG_FILE}" ]; then
        cp "${CONFIG_FILE}" "${CONFIG_BACKUP}"
    fi
}

restore_config() {
    if [ -f "${CONFIG_BACKUP}" ]; then
        mv "${CONFIG_BACKUP}" "${CONFIG_FILE}"
    fi
}

# =============================================================================
# 主程序
# =============================================================================

log "Starting Ablation Study"
log "Output base: ${OUTPUT_BASE}"

# 创建输出目录
mkdir -p "${OUTPUT_BASE}"

# 检查数据集是否存在
if [ ! -d "${DATASET_PATH}" ]; then
    log "WARNING: Dataset not found at ${DATASET_PATH}"
    log "Please update DATASET_PATH in this script"
fi

# 运行所有实验
for exp in "${EXPERIMENTS[@]}"; do
    # 解析参数（去掉注释）
    exp_clean=$(echo "$exp" | cut -d'#' -f1)
    IFS='|' read -r exp_name morphology adaptive_pyramid fb_check <<< "$exp_clean"

    # 去除首尾空格
    exp_name=$(echo "$exp_name" | xargs)
    morphology=$(echo "$morphology" | xargs)
    adaptive_pyramid=$(echo "$adaptive_pyramid" | xargs)
    fb_check=$(echo "$fb_check" | xargs)

    run_experiment "$exp_name" "$morphology" "$adaptive_pyramid" "$fb_check"
done

log "=========================================="
log "All ablation experiments completed!"
log "Results saved to: ${OUTPUT_BASE}"
log "=========================================="

# 提示用户运行评估
echo ""
echo "To evaluate results, run:"
echo "  python3 ${SCRIPT_DIR}/evaluation/evaluate_ablation.py"
