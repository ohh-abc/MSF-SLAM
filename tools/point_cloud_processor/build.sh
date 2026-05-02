#!/bin/bash

# 点云后处理工具编译脚本

cd "$(dirname "$0")"

echo "========== 编译点云后处理工具 =========="

# 创建构建目录
mkdir -p build
cd build

# 运行CMake
cmake .. -DCMAKE_BUILD_TYPE=Release

# 编译
make -j$(nproc)

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ 编译成功！"
    echo ""
    echo "可执行文件位置: $(pwd)/process_pointcloud"
    echo ""
    echo "使用方法:"
    echo "  ./process_pointcloud <输入.pcd> <输出.pcd> [选项]"
    echo ""
    echo "示例:"
    echo "  ./process_pointcloud ../../DenseMap.pcd ../../DenseMap_processed.pcd"
    echo "  ./process_pointcloud ../../DenseMap.pcd output.ply --voxel-size 0.02"
    echo ""
else
    echo ""
    echo "❌ 编译失败"
    exit 1
fi
