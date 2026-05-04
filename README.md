# MSF-SLAM

在 ORB-SLAM3 基础上扩展了 YOLO + SAM2 语义分割，用于动态场景下的鲁棒 SLAM，并支持可选的稠密 TSDF 建图。

---

## 依赖项

```bash
# 核心依赖
sudo apt install -y cmake libgl1-mesa-dev libglew-dev libboost-all-dev libeigen3-dev

# OpenCV 4.x（含 contrib 模块）
sudo apt install -y libopencv-dev libopencv-contrib-dev

# PCL
sudo apt install -y libpcl-dev

# Pangolin（从源码编译）
git clone https://github.com/stevenlovegrove/Pangolin.git
cd Pangolin && cmake -B build && cmake --build build -j$(nproc) && sudo cmake --install build
cd ..

# ONNX Runtime（用于 YOLO + SAM2）
# 从 https://github.com/microsoft/onnxruntime/releases 下载预编译版本
# 然后解压到 /usr/local（或在 CMake 中设置 ONNXRUNTIME_ROOT_PATH）
tar -xf onnxruntime-linux-x64-*.tgz
sudo cp -r onnxruntime-linux-x64-*/include/* /usr/local/include/
sudo cp -r onnxruntime-linux-x64-*/lib/*     /usr/local/lib/
sudo ldconfig
```

---

## 编译

```bash
git clone <repo_url> MSF-SLAM && cd MSF-SLAM

# 编译第三方库
chmod +x build.sh && ./build.sh

# 或手动编译
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
cd ..
```

> **TensorRT**（可选，加速推理）：
> ```bash
> cmake .. -DCMAKE_BUILD_TYPE=Release -DUSE_TENSORRT=ON
> ```

---

## ONNX 模型

预训练 ONNX 模型须放置于 `models/` 目录下：

| 文件 | 说明 |
|------|-------------|
| `yolov11n.onnx` | YOLOv11-nano — 动态目标检测 |
| `image_encoder.onnx` | SAM2 图像编码器 |
| `image_decoder.onnx` | SAM2 掩码解码器 |
| `memory_encoder.onnx` | SAM2 记忆编码器 |
| `memory_attention_opt.onnx` | SAM2 记忆注意力模块 |

下载链接：[SAM2 ONNX](https://github.com/IDEA-Research/Grounded-SAM-2) · [YOLOv11](https://github.com/ultralytics/assets/releases)

---

## 数据集准备 — TUM RGB-D

1. 从 [https://cvg.cit.tum.de/data/datasets/rgbd-dataset](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) 下载序列
2. 解压到 `dataset/` 目录：
   ```
   dataset/
   └── rgbd_dataset_freiburg3_walking_xyz/
       ├── rgb/          *.png
       ├── depth/        *.png
       ├── rgb.txt
       ├── depth.txt
       └── groundtruth.txt
   ```
3. 生成 `associations.txt`：
   ```bash
   python3 tools/associate_tum.py dataset/rgbd_dataset_freiburg3_walking_xyz
   # 输出：dataset/rgbd_dataset_freiburg3_walking_xyz/associations.txt
   # 可选参数：
   #   --max_diff 0.02    时间戳最大差值（秒，默认：0.02）
   #   -o path.txt        自定义输出路径
   ```

---

## 运行

### RGB-D TUM

```bash
./Examples/RGB-D/rgbd_tum \
    Vocabulary/ORBvoc.txt \
    Examples/RGB-D/TUM3.yaml \
    dataset/rgbd_dataset_freiburg3_walking_xyz \
    dataset/rgbd_dataset_freiburg3_walking_xyz/associations.txt
```

fr1 / fr2 / fr3 序列分别使用 `TUM1.yaml` / `TUM2.yaml` / `TUM3.yaml`。

### RGB-D RealSense D435i

```bash
./Examples/RGB-D/rgbd_realsense_D435i \
    Vocabulary/ORBvoc.txt \
    Examples/RGB-D/RealSense_D435i.yaml
```

### 单目 TUM

```bash
./Examples/Monocular/mono_tum \
    Vocabulary/ORBvoc.txt \
    Examples/Monocular/TUM3.yaml \
    dataset/rgbd_dataset_freiburg3_walking_xyz
```

---

## 配置文件

| 文件 | 用途 |
|------|---------|
| `Examples/RGB-D/TUM*.yaml` | 相机内参、ORB 参数、可视化设置 |
| `config/dense_mapping_config.yaml` | TSDF 稠密建图 — 体素大小、深度范围、滤波 |
| `config/coco.names` | 用于动态目标过滤的 YOLO 类别名称 |

`dense_mapping_config.yaml` 关键参数：

```yaml
DenseMapping.voxel_resolution: 0.005       # 5mm 体素（越小细节越丰富，但速度越慢）
DenseMapping.max_depth: 5.0                # 传感器最大深度（米）
DenseMapping.enable_dynamic_filtering: 1   # 1 = 使用 YOLO+SAM2 掩码过滤动态点
DenseMapping.enable_voxelization: 0        # 0 = 原始点云，1 = TSDF 体素融合
```

---

## 输出结果

程序退出后（点击可视化界面中的 **Save & Quit**，或按 Ctrl+C）：

| 文件 | 内容 |
|------|---------|
| `CameraTrajectory.txt` | 完整相机轨迹（TUM 格式） |
| `KeyFrameTrajectory.txt` | 仅关键帧轨迹（TUM 格式） |
| `pcd/*.pcd` | 稠密点云（启用稠密建图时生成） |

与真值轨迹进行评估：
```bash
python3 evaluation/evaluate_ate.py \
    dataset/rgbd_dataset_freiburg3_walking_xyz/groundtruth.txt \
    CameraTrajectory.txt --plot result.png
```

---

## 可视化界面布局

Pangolin 可视化界面采用分栏布局：

```
┌──────────┬──────────────────────────┬────────────┐
│  控制面板  │       3D 地图视图          │   统计信息  │
│  220 px  │  （关键帧、地图点、相机轨迹）  │ （状态、KF、│
│          │                          │    MP 数量）│
│          ├──────────────────────────┴────────────┤
│          │       当前帧（嵌入显示，无弹窗）          │
└──────────┴───────────────────────────────────────┘
```

左侧面板控件说明：

| 按钮 | 功能 |
|--------|--------|
| Follow Camera | 将 3D 视图锁定到当前相机位姿 |
| Camera View / Top View | 切换第一人称视角与俯视视角 |
| Show Points / KeyFrames / Graphs | 切换地图元素的显示/隐藏 |
| Localize Only | 禁止地图更新（仅重定位模式） |
| Step-by-Step | 暂停跟踪，逐帧推进 |
| Reset Map | 丢弃当前地图并重新启动 |
| Save & Quit | 保存轨迹并正常退出 |
