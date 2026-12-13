# MSF-SLAM

在 ORB-SLAM3 基础上扩展了 YOLO + SAM2 语义分割，用于动态场景下的鲁棒 SLAM，并支持可选的稠密 TSDF 建图。

默认打开 YOLO + SAM2、红色动态掩膜叠加、PAC-LK，以及光流几何一致性（GCC）。画面和逐帧导出都用红色半透明掩膜标出动态区域。对照实验可以把 `MSF_SEMANTIC`、`MSF_PAC_LK` 或 `MSF_GCC` 设为 `0` 来关闭对应模块。模型权重、数据集和运行结果不放进代码分支，需要单独准备到 `models/` 和 `dataset/`。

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

主程序通过 CMake 的 `g2o` target 链接位姿优化库，自动使用同一次构建的
Eigen 和编译选项，匹配的库输出到 `lib/libg2o.so`。不要手动替换为
`Thirdparty/g2o/lib/libg2o.so`；独立 Release 构建的 `-march=native` 与主程序
Debug 构建混用会改变 Eigen 对象布局，导致首次位姿优化时段错误。
可运行以下回归检查，验证顶点备份恢复和 RGB-D 位姿优化：

```bash
cmake --build build --target rgbd_tum test_g2o_pose -j2
./tools/test_g2o_pose
```

本机已用当前量化配置完成 `freiburg3_walking_xyz` 两次完整的 827 帧运行，
正常保存轨迹、稠密地图并退出。崩溃栈、构建记录、耗时和轨迹误差见
`evaluation_results/crash_fix/validation.json`；完整运行成功并不表示轨迹精度达标。

---

## ONNX 模型

预训练 ONNX 模型须放置于 `models/` 目录下：

| 文件 | 说明 |
|------|-------------|
| `dg_yolo.onnx` | Dg-YOLO FP32 基准，RepConv/DCNv3/DyHead/P2 |
| `quantized/dg_yolo_fp16.onnx` | 默认检测器，TensorRT 混合 FP16 |
| `yolov11n.onnx` | 原 YOLO11n 模型，保留用于对照实验 |
| `image_encoder.onnx` | 默认 SAM2 编码器，TensorRT FP32 |
| `image_decoder.onnx` | SAM2 掩码解码器 FP32 基准 |
| `quantized/image_decoder_fp16.onnx` | 默认 SAM2 解码器，CUDA 混合 FP16 |
| `memory_encoder.onnx` | SAM2 记忆编码器 |
| `memory_attention_opt.onnx` | SAM2 记忆注意力模块 |

下载链接：[SAM2 ONNX](https://github.com/IDEA-Research/Grounded-SAM-2) · [YOLOv11](https://github.com/ultralytics/assets/releases)

### Dg-YOLO 接入

`Dynamic-SLAM-YOLO/` 是训练数据集，类别顺序为 `0=person, 1=cat, 2=dog`，
当前已将 `dg_yolo/runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt`
导出到 `models/dg_yolo.onnx`，再生成 `models/quantized/dg_yolo_fp16.onnx`。
`config/inference_config.yaml` 和代码默认模型均指向该低精度文件。
训练日志记录第 187 轮早停，最佳结果来自第 137 轮。
导出基准使用静态 FP32、opset17、未内置 NMS 的 ONNX；RepConv 等价融合，
DCNv3 保留学习到的偏移和调制，P2/P3/P4/P5 四尺度输出为 `[1,7,34000]`。
权重来源、SHA256 和 PyTorch/ONNX 数值对照保存在 `models/dg_yolo.onnx.dg.json`。

重新训练后，在项目根目录使用 `dg_yolo/scripts/deploy_slam.py` 安装新权重。
脚本在临时目录导出，检查权重有限性、类别、四尺度结构、输入输出形状及数值一致性，
全部通过后才替换部署文件，不修改源 checkpoint。需要既有 Conda 环境和
`ultralytics==8.3.231`、ONNX、ONNX Runtime：

```bash
conda activate slam
YOLO_CONFIG_DIR="$PWD/dg_yolo/.ultralytics" \
PYTHONPATH="$PWD/dg_yolo/.cache/slam_export_deps" \
LD_LIBRARY_PATH="$CONDA_PREFIX/lib" \
LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6:$CONDA_PREFIX/lib/libjpeg.so.8" \
python dg_yolo/scripts/deploy_slam.py \
    --checkpoint runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt
```

本机固定版本 Ultralytics 已隔离放入 `.cache/slam_export_deps`，未改变 Conda 内安装包。
上述库路径仅用于本机 Python 导出时解决 OpenCV 的 C++/JPEG 库冲突；运行 C++ SLAM
仍使用原启动命令。换机器时按 `dg_yolo/requirements.txt` 准备导出环境。

检测接口支持静态 float32 输入 `[1,3,H,W]`、未内置 NMS 的输出 `[1,4+类别数,N]`。
类别名称优先读取 ONNX 的 `names` 元数据；无元数据的三类输出按上述数据集顺序解析。
输入使用等比例 letterbox、114 填充、RGB CHW 和 `/255` 归一化；检测框去除填充后
还原到原图。person、cat、dog 分别进行 NMS，再传给 SAM2 和后续动态特征过滤。
更换模型后需重新校准生成对应的 INT8 文件。

更换训练权重后，需重新生成低精度候选并做输出对照。详细命令见下方
“模型量化与推理加速”；更换模型、GPU 或 TensorRT 版本时使用新的缓存目录，
避免复用旧权重构建的引擎。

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
| `config/inference_config.yaml` | YOLO/SAM2 模型路径、TensorRT/FP16/INT8 与推理频率 |
| ONNX `names` 元数据 | YOLO 类别名称及 ID；动态过滤使用 person、cat、dog |

逐帧运行效果保存参数位于数据集 YAML 中：

```yaml
System.SaveFrameResults: 1        # 1 = 每个 Track 调用保存一帧，0 = 关闭
System.FrameResultFormat: "jpg"   # jpg 或 png
System.FrameResultQuality: 95     # JPG 质量（1～100）
```

离线数据集运行（构造 `System` 时传入了序列名）默认开启保存；配置项可显式覆盖默认值。

`dense_mapping_config.yaml` 关键参数：

```yaml
DenseMapping.voxel_resolution: 0.005       # 5mm 体素（越小细节越丰富，但速度越慢）
DenseMapping.max_depth: 5.0                # 传感器最大深度（米）
DenseMapping.enable_dynamic_filtering: 1   # 1 = 使用 YOLO+SAM2 掩码过滤动态点
DenseMapping.enable_voxelization: 0        # 0 = 原始点云，1 = TSDF 体素融合
```

### 模型量化与推理加速

默认配置已经在 **RTX 3060 Laptop GPU / 6 GiB / 驱动 580.178.04** 上验证，
C++ ONNX Runtime 为 1.21.1，TensorRT 为 10.13.3。精度和后端按组件选择：

| 组件 | 默认模型 | 后端 / 精度 |
|------|----------|-------------|
| Dg-YOLO | `quantized/dg_yolo_fp16.onnx` | TensorRT 混合 FP16，DCNv3 采样仍为 FP32 |
| SAM2 编码器 | `image_encoder.onnx` | TensorRT FP32 |
| SAM2 解码器 | `quantized/image_decoder_fp16.onnx` | CUDA 混合 FP16 |

每 5 帧执行一次检测分割，间隔帧复用掩膜。所有公开 ONNX 输入输出保持 float32，
现有 C++ 输入、检测框和 SAM2 prompt 接口继续可用。FP16 转换保留
LayerNorm、Softmax、GridSample 等敏感算子的 FP32；SAM2 编码器的 TensorRT
FP16 压力测试曾切换到另一张候选 mask，因此默认保留 FP32。解码器选择 CUDA
FP16，避免把 TensorRT 的更大数值变化传到 mask 选择。

使用 Bonn/TUM 共 48 帧重新校准了 YOLO、SAM2 编码器及解码器的 INT8 候选。
解码器使用真实图像编码特征和检测框进行校准，不用随机 embedding。INT8 测试
有检测/小目标掩膜变化；CUDA INT8 也未带来加速，因此这些候选保留在
`models/quantized/`，默认启用通过对照的组合。GPU INT8 的执行方式见
[ONNX Runtime 量化文档](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#quantization-on-gpu)，
后端参数见 [TensorRT EP 文档](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html)。

12 帧对照和另外四个序列的 12 帧压力检查全部通过，检测框数量与类别一致，
24 帧掩膜平均 IoU 为 0.9936。GPU 检测加 **单框分割** 的实测均值：

| 方案 | 平均耗时 |
|------|----------|
| 原配置：CUDA Dg-YOLO FP32 + 原 SAM2 INT8 编码器 + FP32 解码器 | 197.6 ms |
| 全 FP32 CUDA 基准 | 142.2 ms |
| 当前通过验证的组合 | 93.7 ms |

相比原配置，该子流程约快 2.1 倍；这不是整套 SLAM 帧率或 ATE 的测量。
详细结果、被拒绝的 INT8/全 TensorRT FP16 候选和压力检查均保存在
`evaluation_results/quantization/`。TensorRT 首次构建引擎需数分钟，缓存后的本机
会话初始化约数秒；缓存目录为 `trt_cache/dg_quantized_sm86`，相对路径按项目根目录解析。

TensorRT 已使用 `-DUSE_TENSORRT=ON` 编译。每个模型独立按 TensorRT → CUDA → CPU
回退，TensorRT 构建失败时先尝试 CUDA。`Inference.sam2_encoder_fp16` /
`Inference.sam2_decoder_fp16` 和对应的 `_tensorrt`、`_int8` 开关可以分别设置。
`Inference.fp16` 和 `Inference.int8` 控制 TensorRT 构建精度；模型路径决定实际
加载的权重精度，单独改开关不会生成低精度权重。

重新生成候选（在项目根目录，沿用现有 Conda 环境，不改 CUDA 或驱动）：

```bash
conda activate slam
LD_LIBRARY_PATH="$CONDA_PREFIX/lib" \
LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6:$CONDA_PREFIX/lib/libjpeg.so.8" \
python tools/quantize_models.py --model all --precision both --samples 48
```

脚本默认使用 Bonn person_tracking2、Bonn crowd2 和 TUM walking_xyz 的 RGB 图像，
将候选及源模型 SHA256、校准清单、排除节点写入 `models/quantized/`。
`--exclude-node` 可保留敏感层，`--method percentile` 可用于进一步校准实验。
生成后必须验证，避免仅按文件尺寸选择默认权重。

复现默认组合的 GPU 检查（默认不启用 profiler，避免计时受影响）：

```bash
cmake -S . -B build -DUSE_TENSORRT=ON
cmake --build build --target benchmark_inference -j2
./tools/benchmark_inference "$PWD" \
    "$PWD/evaluation_results/quantization/recheck.json" trt-encoder \
    models/quantized/dg_yolo_fp16.onnx models/image_encoder.onnx \
    models/quantized/image_decoder_fp16.onnx \
    "$PWD/evaluation_results/quantization/frames.json" 8
python tools/compare_inference.py \
    --baseline evaluation_results/quantization/baseline_cuda_stable.json \
    --candidates evaluation_results/quantization/recheck.json \
    --output evaluation_results/quantization/recheck_comparison.json
```

`trt-encoder` 表示 YOLO 与编码器使用 TensorRT、解码器使用 CUDA。
工具也支持 `cpu`、`cuda`、`trt-fp16`、`trt-int8`，负的重复次数会开启算子 profiler。
在受限执行环境中访问不到 GPU 时，应在宿主机运行该检查；不能据此判断宿主机
没有 CUDA 设备。量化预处理和敏感节点的回归检查为：

```bash
LD_LIBRARY_PATH="$CONDA_PREFIX/lib" \
LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6:$CONDA_PREFIX/lib/libjpeg.so.8" \
python -m unittest discover -s tools/tests -v
```

---

## 输出结果

程序退出后（点击可视化界面中的 **Save & Quit**，或按 Ctrl+C）：

| 文件 | 内容 |
|------|---------|
| `CameraTrajectory.txt` | 完整相机轨迹（TUM 格式） |
| `KeyFrameTrajectory.txt` | 仅关键帧轨迹（TUM 格式） |
| `output/<运行时间>/frames/frame_*.jpg` | 每一帧带分割掩膜、跟踪点、动态目标框和状态栏的运行效果 |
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
