#!/bin/bash

# 一键优化稠密地图
# 用法: ./process_map.sh [输入文件]
# 默认处理项目根目录下的 DenseMap.pcd

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR/.."
PROCESSOR="$SCRIPT_DIR/point_cloud_processor/build/process_pointcloud"

# 修复Anaconda库冲突
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

# 输入文件 (默认为项目根目录的DenseMap.pcd)
INPUT="${1:-$PROJECT_DIR/DenseMap.pcd}"

# 检查处理器
if [ ! -f "$PROCESSOR" ]; then
    echo "❌ 点云处理器未编译，正在编译..."
    cd "$SCRIPT_DIR/point_cloud_processor"
    ./build.sh
    cd "$PROJECT_DIR"
fi

# 检查输入文件
if [ ! -f "$INPUT" ]; then
    echo "❌ 找不到输入文件: $INPUT"
    echo ""
    echo "请先运行SLAM生成DenseMap.pcd，或指定输入文件:"
    echo "  ./tools/process_map.sh your_map.pcd"
    exit 1
fi

# 生成输出文件名
BASENAME=$(basename "$INPUT" .pcd)
DIRNAME=$(dirname "$INPUT")
OUTPUT="$DIRNAME/${BASENAME}_optimized.pcd"

echo "========================================"
echo "  稠密地图优化处理"
echo "========================================"
echo "输入: $INPUT"
echo "输出: $OUTPUT"
echo "----------------------------------------"

# 执行SOR滤波
"$PROCESSOR" "$INPUT" "$OUTPUT" --sor-k 50 --sor-std 1.0

if [ $? -eq 0 ]; then
    echo "----------------------------------------"
    echo "✅ 处理完成！"
    echo "优化后地图: $OUTPUT"
    echo ""
    echo "查看地图: pcl_viewer $OUTPUT"
else
    echo "❌ 处理失败"
    exit 1
fi
