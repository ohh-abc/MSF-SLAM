# Dg-YOLO：Dynamic-SLAM-YOLO 检测前端

这是按给定规范实现的可训练 YOLO11n 检测工程：RepConv、DCNv3、DyHead、P2 四尺度 PAN-FPN，支持训练、验证、六种消融、预测、ONNX/TorchScript/TensorRT 导出，以及原始像素 boxes → SAM2 prompt 接口。SAM2 的模型初始化和图像 embedding 由下游负责，本工程不训练 SAM2。

实现中的 DCNv3-C3k2 残差增强及 DyHead 适配器是为保留 COCO 预训练参数而设计的工程实现。它按任务要求实现三种注意力和四项改进；不声称是论文作者未提供的逐层源码，也不承诺未经正式训练的论文精度。

## 工程结构

```text
dg_yolo/
  README.md                      使用、实现边界、训练/评估/部署命令
  CODE_LISTING.md                 先目录、再逐文件完整源码、最后运行命令
  requirements.txt               项目依赖参考，不指定 CUDA 轮子
  requirements-extra.txt         本机实际安装的辅助依赖清单
  configs/
    yolo11n-dg.yaml               完整 P2/P3/P4/P5 网络及 dg 消融开关
    train.yaml                   默认 200 epoch 配置
    train-rtx3080ti.yaml          本机 12 GiB 预设：batch4、nominal16、显存预算
    augment.yaml                 低概率 Mosaic/MixUp 等增强
    data.yaml                    本机 Dynamic-SLAM-YOLO，3 类
    data-indoor12.example.yaml    12 类扩展模板，需重新标注
    sequence_split.example.yaml  视频序列级划分模板
    mask_classes.example.yaml    mask 像素类别映射模板
  datasets/dynamic/data.yaml     标准数据入口，引用现有数据集
  models/
    repconv.py                   三分支卷积及等价融合
    dcnv3.py                     官方/torchvision/PyTorch 后端和 C3k2
    dyhead.py                    DyHeadBlock、DyDetect
    yolo11n_dg.py                 parser 注册、消融、迁移、YOLO/trainer 扩展
  utils/
    common.py                    Conda 检查、绝对路径、日志
    data.py                      标注校验与数据审计
    evaluation.py                面积 AP、TP/FP/FN、FLOPs、同步 FPS
    box_prompt.py                SAM2 原始像素 XYXY 接口
    cuda_diagnostics.py          CUDA 内存采样、预算及故障记录
  train.py / val.py / predict.py / export.py
  scripts/
    check_environment.py         本机版本/算子探测，不改 CUDA
    setup_conda.ps1              沿用现有 Conda，补齐辅助依赖
    convert_dataset.py           COCO/VOC/mask 转 YOLO 或只读审计
    auto_label.py                名称映射的伪标签生成
    smoke_test.py                真实数据小样本副本训练
    run_ablations.ps1            六种消融顺序训练
    verify_exports.py           完整检测器导出与动态尺寸数值核对
    bundle_project.py           逐文件源码全集和工程压缩包
  tests/                         融合、梯度、迁移、导出及评估测试
  docs/cuda_training_failure.md   首轮 CUDA 中断证据与排查命令
  reports/                       本机配置、数据审计及验证记录
  runs/                          实际训练、验证、导出的产物
```

## 本机环境：保持现状

本机已存在 Conda 环境 `yolov11`，前缀 `C:\Users\13554\.conda\envs\yolov11`；Conda 可执行文件 `D:\Anaconda3\Scripts\conda.exe`。实际验证配置：

| 项目 | 本机值 |
|---|---|
| Python | 3.10.19，Conda |
| PyTorch / torchvision | 2.1.2+cu118 / 0.16.2+cu118 |
| PyTorch 自带 CUDA runtime | 11.8 |
| GPU | NVIDIA GeForce RTX 3080 Ti，12 GiB |
| NVIDIA 驱动 | 2026-10-07 初次验证为 595.95；2026-10-08 排查读到 610.60 |
| 本机 nvcc | 11.1 |
| Ultralytics | 8.3.231，parser 扩展锁定此版本 |

按“环境全部依据本机，不重新选择 CUDA”的要求，保留 cu118；没有改为最初示例中的 CUDA12。驱动兼容上限、系统 nvcc 和 PyTorch runtime 是三个不同值。排查没有安装或更换驱动，读到的驱动版本变化不能单独证明它导致了训练中断。本机预设显式使用已验证的 torchvision DCNv3 算子，无需编译 InternImage 扩展。也可以强制 `--dcn-backend pytorch` 进行算子对照，但当前纯 PyTorch 采样实现可能占用更多内存。缺少的 pycocotools、TensorBoard、pytest 已在此 Conda 环境中补齐，PyTorch/torchvision/CUDA 保持原版本。

在 PowerShell 中使用：

```powershell
Set-Location E:\VSLAM_ZHL\dg_yolo
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
conda activate yolov11
python scripts/check_environment.py --probe-gpu
python -m pytest tests -q
```

如果当前终端未加载 Conda 激活脚本，可使用 `conda run --no-capture-output -n yolov11 python ...`。`--no-capture-output` 避免本机 Conda 在 GBK 终端中二次编码 Unicode 日志出错。所有入口检查 `sys.prefix/conda-meta`；不会创建 venv 或换 Python。

辅助依赖检查/安装脚本：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_conda.ps1 -CondaExe D:\Anaconda3\Scripts\conda.exe
# 只有缺少依赖时才使用安装选项，现有 torch/torchvision/CUDA 由约束保护：
powershell -ExecutionPolicy Bypass -File scripts/setup_conda.ps1 -CondaExe D:\Anaconda3\Scripts\conda.exe -Install
```

不使用 `pip install -U torch`、额外 CUDA index 或 CUDA 编译安装命令。安装脚本从 `requirements-extra.txt` 补齐辅助依赖，Ultralytics 固定版本安装使用 `--no-deps`，并锁住已安装的 torch/torchvision/torchaudio/NumPy/OpenCV，保留本机已能运行的视觉栈。`requirements.txt` 是完整依赖参考，本机应优先使用该脚本，避免整体依赖解析改变已安装的 NumPy/OpenCV。Ultralytics 自动安装依赖功能被关闭。不要升级锁定的 Ultralytics 版本；parser 在发现版本不兼容时明确报错。

## 实际数据集与类别

现有数据集位于 `E:\VSLAM_ZHL\Dynamic-SLAM-YOLO`，原 `dataset.yaml` 的 Linux 根路径已过期。本工程通过 `configs/data.yaml` 生成 `.cache/data/` 下的本机绝对路径配置，不改动原 YAML，不复制完整数据集。

```text
Dynamic-SLAM-YOLO/
  images/train/    25,740 张
  images/val/       2,860 张
  labels/train/    与图像同名 .txt
  labels/val/
  metadata/        manifest、类别统计、划分记录
```

真实类别固定为 `0: person, 1: cat, 2: dog`。只读审计检查了全量文件配对和归一化坐标：没有缺失/非法标签、没有同路径跨划分；发现训练集中一行重复标注，未修改原数据。Ultralytics 读取时会去除重复行。审计的路径检查不等价于内容/时间泄漏检查；现有数据的内容分组由原 metadata 管理。

当前数据没有 box、laptop、chair、table；不能把未标注物体当作这些类别的训练标签，也无法报告它们的真实召回率。`data-indoor12.example.yaml` 显式提供十二类扩展顺序；使用时必须按该顺序重标/转换并增加对应数据。评估对缺少的关注类别输出 `not_in_dataset`。

```powershell
python scripts/convert_dataset.py --format verify --data configs/data.yaml --report reports/dataset_audit.json
# 可额外实际解码每张图片，耗时更长：
python scripts/convert_dataset.py --format verify --data configs/data.yaml --check-images --report reports/dataset_decode_audit.json
```

类别表示潜在动态物体，不判断它是否正在运动；运动判断交给几何/光流/SLAM 后端。

## 网络与预训练迁移

`RepConv` 使用 3×3 Conv+BN、1×1 Conv+BN，以及在 `c1=c2、stride=1` 时的 Identity+BN；激活施加在求和后。`eval()` 后调用 `switch_to_deploy()`，按 BN running statistics 折叠各分支、将 1×1/identity 放入 3×3 中心，得到单个带 bias 的卷积。支持 groups/dilation，导出与普通预测融合前自动处理。训练模式直接融合会报错。

DCNv3 用组共享偏移、沿 K 的 softmax mask、通道输入/输出投影实现采样；没有假装用普通卷积代替形变。官方 CUDA 后端只封装已经安装的 InternImage 算子；自动模式在算子不可用时按官方 → torchvision → PyTorch 回退。致命 CUDA 执行错误直接传播，不在失效的 CUDA context 上继续切换后端。torchvision 后端使用固定 depthwise 权重、组共享调制，并转换 InternImage 的 x-major/(x,y) 顺序为 torchvision 的 y-major/(y,x)。`offset_scale` 同时缩放规则网格与偏移。纯 PyTorch 使用可微 `grid_sample`，AMP 下采样/softmax 维持 FP32，投影使用混合精度。后端的前向和输入/偏移/mask 梯度一致性有数值测试。

`DCNv3_C3k2` 保留原 C3k2 子模块，添加带小幅可学习系数的 DCNv3 残差；`forward_split` 同样保留该残差，防止 Ultralytics exporter 改写 forward 时丢失它。DyHead 将各尺度投影到公共通道，按相邻尺度相关性融合，再执行形变空间对齐/位置门控，最后用 DynamicReLU 做任务/通道注意力；分类和回归还有独立门控。`DyDetect` 继承 Detect，保留原 cv2/cv3、`reg_max=16`、DFL 解码。

P2 在 stride4 处使用 backbone 浅层特征，自顶向下补充 P2、自底向上返回 P3/P4/P5；完整输出 stride `[4,8,16,32]`。`--no-p2` 恢复 `[8,16,32]`。默认三类 full 模型训练参数量为 3,177,544；融合后的参数量另行报告。

`models/yolo11n_dg.py` 在当前进程中扩展上游 `parse_model`，保留其宽度/深度缩放与 YOLO11 legacy 处理，并注册 RepConv、DCNv3_C3k2、DCNv3、DyDetect。未修改 Conda 的 site-packages。原生 `yolo detect train ...` 不会自动导入此扩展，直接使用本工程入口。

加载 `yolo11n.pt` 时按逻辑阶段映射 backbone/PAN 层及 Detect P3/P4/P5，新增 P2 不挤占原 head 权重。标准 Conv 权重转入 RepConv 主分支，其他分支先置为中性，再参与微调。分类数改变导致不兼容的分类参数跳过并重新初始化；迁移数量保存为 `pretrained_transfer.json`。保持 Ultralytics anchor-free、DFL loss、TaskAlignedAssigner、EMA 和训练流程。

还修复了本机实际遇到的初始化 profiling 问题：上游 `get_flops` 使用未初始化 `torch.empty` 输入，可能产生超大/NaN 偏移并使 native DCN 崩溃；本工程只对含 DCNv3 模型把该 profiling 探测输入替换为 `torch.zeros`，训练输入和算法不变。启动日志中的上游 THOP 数字仍可能漏算形变采样，正式对比采用 `val.py` 的面积、复杂度和实测延迟报告。

## 训练与六种消融

默认 `configs/train.yaml`：imgsz640、epochs200、batch16、AdamW、lr0=.001、lrf=.01、weight_decay=.0005、momentum=.937、warmup3、cos_lr、AMP、patience50、workers8、seed0、device0、save_period10。Mosaic=.30、MixUp=.05；HSV、翻转、尺度和位移见配置。最后十个 epoch 关闭 Mosaic。

这份通用配置保留原始任务要求。本机 RTX 3080 Ti 为 12 GiB，推荐从 `configs/train-rtx3080ti.yaml` 开始：保持 640、full/P2 和原优化器日程，改为物理 batch4、nominal batch16、workers2、显式 torchvision 后端和 0.85 的 PyTorch 分配器预算。预算约为 10.2 GiB，只限制此进程的 PyTorch 分配器，不控制桌面或其他 CUDA 库分配。

此前 batch8 的完整数据任务在第一轮 `3105/3218` 处中断，终端显示 `GPU_mem=14.4G`。本机上游显示的是 `memory_reserved()/2**30`，即约 14.4 GiB 的分配器保留量，超过 12 GiB 专用显存；这提示内存压力，但尚不能证明是 OOM、TDR、驱动变化或算子数值异常。失败目录 `runs/dynamic_yolo/yolo11n_dg/weights` 为空，不能恢复该任务。证据与排查见 [CUDA 中断记录](docs/cuda_training_failure.md) 和 [结构化报告](reports/cuda_failure_20261007.json)。

```powershell
# 本机推荐 full 配置，使用现有 COCO yolo11n.pt；新任务名保留失败日志：
python train.py --config configs/train-rtx3080ti.yaml --name yolo11n_dg_b4
# 常规覆盖：
python train.py --config configs/train-rtx3080ti.yaml --data configs/data.yaml --epochs 200 --imgsz 640 --device 0
# 若仍有内存压力，保持 640 和 full/P2，nominal batch 仍为 16：
python train.py --config configs/train-rtx3080ti.yaml --batch 2 --accumulate 8 --name yolo11n_dg_b2
# 小范围同步定位故障；这不是完整数据稳定性验证：
python train.py --config configs/train-rtx3080ti.yaml --cuda-debug --fraction 0.02 --workers 0 --name debug_cuda_b4
# 修改后端/增强/网络开关：
python train.py --config configs/train-rtx3080ti.yaml --dcn-backend pytorch --no-p2 --set mosaic=0.2 --set mixup=0.05
# 从头训练，不加载 COCO 权重：
python train.py --config configs/train-rtx3080ti.yaml --pretrained none
# 只构建模型检查配置：
python train.py --config configs/train-rtx3080ti.yaml --dry-run
# 已审核恢复点的 FP32 恢复方式；当前后台恢复任务已在运行，无需重复执行：
python train.py --config configs/train-stable-fp32.yaml --resume runs/dynamic_yolo/yolo11n_dg_b4/weights/epoch20.pt --resume-name yolo11n_dg_b4_recovered_fp32
```

`--accumulate 4` 通过原生 `nbs=batch*4` 设定，batch4 时 nominal batch16；本机预设已经设置 `nbs=16`，无需另传。warmup 期间沿用上游从 1 开始的累积 ramp，结束后为 4；BatchNorm 每次仍看到物理 batch4。运行结束后 Ultralytics 会 strip 优化器；完整 resume 应使用中断时的 last.pt 或保留 optimizer 的周期 checkpoint，不把已经训练结束并 strip 的文件当作未完成 run。

`--cuda-debug` 启用同步报错和 DCNv3 数值检查，仅用于诊断。`--cuda-memory-fraction` 可覆盖分配器预算，`--memory-log-interval` 控制训练采样频率。新任务保存 `cuda_memory.jsonl`、`cuda_memory_summary.json`；异常时保存 `failure.json`，包含阶段、batch、完整 traceback 和最后缓存的内存记录。最终验证批次限制在训练 batch 内，便于区分训练阶段和验证阶段的内存峰值。没有修改 TDR 注册表。

| --ablation | RepConv | DCNv3 backbone | DyHead | P2 |
|---|---|---|---|---|
| baseline | 关 | 关 | 关 | 关 |
| repconv | 开 | 关 | 关 | 关 |
| dcnv3 | 关 | 开 | 关 | 关 |
| dyhead | 关 | 关 | 开 | 关 |
| p2 | 关 | 关 | 关 | 开 |
| full | 开 | 开 | 开 | 开 |

DyHead 自身的空间注意力使用 DCNv3；因此 dyhead 消融关闭的是 backbone 的 DCNv3 增强，仍保留该头所需的形变对齐。此实验定义在配置和表格中明确区分。

```powershell
python train.py --config configs/train-rtx3080ti.yaml --ablation baseline --name yolo11n_baseline
python train.py --config configs/train-rtx3080ti.yaml --ablation repconv --name yolo11n_repconv
python train.py --config configs/train-rtx3080ti.yaml --ablation dcnv3 --name yolo11n_dcnv3
python train.py --config configs/train-rtx3080ti.yaml --ablation dyhead --name yolo11n_dyhead
python train.py --config configs/train-rtx3080ti.yaml --ablation p2 --name yolo11n_p2
python train.py --config configs/train-rtx3080ti.yaml --ablation full --name yolo11n_full
# 同一 split/seed/日程顺序运行六个实验：
powershell -File scripts/run_ablations.ps1 -Config configs/train-rtx3080ti.yaml -Batch 4 -Accumulate 4 -Epochs 200
```

每次运行保存 `weights/best.pt`、`last.pt`、周期权重、`args.yaml`、`results.csv`、`training.log`、环境/迁移报告、TensorBoard 事件、训练样本和验证图。Windows 加载器问题可先 `--workers 0`。TensorBoard：

```powershell
tensorboard --logdir runs/dynamic_yolo
```

## 2026-10-09 NaN/Inf 恢复

真实 batch4 任务后来在第 46 轮出现 NaN/Inf。只读权重审计确认：`last.pt`、`best.pt`、`epoch30.pt`、`epoch40.pt` 含 BatchNorm `running_var=Inf`，而被检查的可训练参数和优化器状态全部有限；这些文件不能恢复或作为正式评估权重。最近有限的恢复点为 `epoch20.pt`（已完成 21 轮），其中 BN running_var 最大值 64864，接近 FP16 最大有限值 65504。峰值 allocated 约 3.39 GiB、reserved 约 6.60 GiB，OOM/重试均为零，此次故障与此前第一轮 CUDA unknown error 分开记录。

本机 Ultralytics 8.3.231 的训练验证、checkpoint 保存及最终 strip 存在模型状态 half 转换路径；工程修复对所有 `DgDetectionTrainer` 模式执行完整 FP32 验证，训练 checkpoint 保留 FP32 模型及优化器状态，最终 strip 清除优化器并保留 FP32 模型，保存/恢复时检查有限性。详细证据、行为边界与原始 loss 触发点的不确定性见 [NaN/Inf 恢复记录](docs/nan_training_failure.md) 和 [原始 checkpoint 审计](reports/checkpoint_nan_initial.json)。新增稳定恢复配置 `configs/train-stable-fp32.yaml` 保留 640、full/P2、batch4、nbs16，关闭 AMP、基础 LR 改为 `.0003`，开启 DCNv3 数值检查。

正式恢复任务已于 **2026-10-09 15:18:59 +08:00** 在后台启动，Conda 进程 PID 为17808，新目录为 `runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32`。截至15:20，真实日志确认从第22轮恢复至200轮，使用全量25,740张train、2,860张val、workers2，并已完成至少95个训练batch，loss有限，终端GPU_mem约3.48G。启动记录和标准输出/错误日志位于 `runs/launches/fp32-recovery-20261009-151859/`，可查看 [本机训练输出](runs/launches/fp32-recovery-20261009-151859/stdout.log)。尚未完成200轮；当前无需重复执行以下恢复命令：

```powershell
conda activate yolov11
Set-Location E:\VSLAM_ZHL\dg_yolo
python train.py --config configs/train-stable-fp32.yaml --resume runs/dynamic_yolo/yolo11n_dg_b4/weights/epoch20.pt --resume-name yolo11n_dg_b4_recovered_fp32
```

该命令从第 22/200 轮继续，保留已保存的优化器动量、EMA 和 epoch 进度，在新目录记录结果。FP32/LR 覆盖由本工程的受限恢复入口显式应用；普通 `--resume --no-amp --lr0 ...` 在上游会丢弃这些覆盖，不能替代该方案。学习率幅度调整后，实验协议与原 AMP 任务已有变化。原失败目录保留，后续验证/推理使用恢复任务产生并通过有限性检查的新权重。修复不需要改变现有 Conda、PyTorch/torchvision 或 CUDA。

实际 FP32 恢复短测已完成：`runs/recovery_probe/fp32_resume_probe` 使用256张 train、8张 val、full/P2、640、batch4、nbs16、累积4、workers0，AMP关闭，完成64个训练 batch、epoch验证和best重载最终验证，用时35.604秒。确认第22/200轮启动、439项优化器状态及EMA准确恢复、基础LR重设为`.0003`；原始epoch20.pt未修改。两次验证均为FP32，周期epoch21.pt保留有限FP32模型/优化器，最终best/last保留有限FP32模型。峰值allocated 2.52689 GiB、reserved 3.18164 GiB，OOM/重试为零。8张小验证集P=.96124、R=.54050、mAP50=.61930、mAP50-95=.43147，仅用于功能诊断，不能代表全量指标或200轮稳定性。见 [精简验证报告](reports/nan_recovery_summary.json) 和本机 [完整逐张量报告](reports/fp32_recovery_validation.json)；完整报告不包含在源码包内。

## 验证和运行效率

以下验证、预测和导出命令使用恢复任务的新权重；需等待新目录实际产生并通过有限性检查的 `best.pt`，不要使用原失败任务的同名文件。

```powershell
python val.py --weights runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt --data configs/data.yaml --device 0 --batch 4
python val.py --weights runs/dynamic_yolo/yolo11n_full/weights/best.pt --baseline-weights runs/dynamic_yolo/yolo11n_baseline/weights/best.pt --data configs/data.yaml --device 0 --batch 4 --name full_vs_baseline
```

输出 Ultralytics mAP50、mAP50-95、macro P/R/F1、混淆矩阵、PR/F1/P/R 曲线和验证预测图，以及 COCO AP_small/medium/large（IoU .50:.05:.95；原始图像像素面积；小/中阈值 32²/96²；COCO maxDets100）。没有相应 GT 的类别/面积 AP 为 JSON null，避免把未定义值当作零。

`--conf .001` 是 AP 的低阈值；`--fixed-conf .25 --match-iou .5` 另算按分数一对一匹配的 TP/FP/FN、每类召回、`FP/(TP+FP)` 和 FP/image。目标检测没有自然的全部真负框集合，因此该误检比例不冒充传统 TN-based FPR。默认重点关注 person/box/laptop/chair，缺少类别显式标注。

参数量同时报告原 checkpoint 和融合部署模型。FLOPs 用实际输入尺寸的 THOP 卷积 MAC×2，再补充 DCN 双线性/调制采样和 Attention 矩阵乘估计；不把 softmax、坐标运算、内存/调度开销算成精确 FLOPs。FPS 用 batch1、warmup、CUDA synchronize 测量，同时报告纯 forward 和内存中图片完整 preprocess+infer+NMS，含均值/中位/P95 延迟，排除读盘、SAM2/SLAM。

COCO80 模型也可作为 `--baseline-weights yolo11n.pt` 检查评估接口；类别按名称映射，例如 COCO cat15/dog16 对应数据 cat1/dog2。这不替代在相同 Dynamic-SLAM-YOLO 日程上微调的三类 baseline，也不用于声称改进幅度。JSON/CSV 位于 `runs/dynamic_yolo/eval/<name>/`。

## 数据转换及伪标签

YOLO 文本每行 `class_id center_x center_y width height`，坐标归一化到 `[0,1]`，空文件代表已确认的无目标图片。缺失标注默认报错，不静默当作负例。

```powershell
# 保留原数据集明确的 train/val 划分，各调用一次：
python scripts/convert_dataset.py --format coco --images E:/annotations/images/train --annotations E:/annotations/train.json --output datasets/converted --names person cat dog --split train
python scripts/convert_dataset.py --format voc --images E:/annotations/images/val --annotations E:/annotations/xml/val --output datasets/converted --names person cat dog --split val
# 视频序列用明确 manifest，禁止随机按连续帧划分：
python scripts/convert_dataset.py --format masks --images E:/sequences/rgb --annotations E:/sequences/masks --output datasets/tum_yolo --names person cat dog --class-map configs/mask_classes.example.yaml --split-manifest configs/sequence_split.example.yaml
# 无真实检测标注时，先生成独立伪标签，人工审查后再训练：
python scripts/auto_label.py --source E:/tum_sequence/rgb --output datasets/tum_pseudo --split train --data configs/data.yaml --weights yolo11n.pt --conf 0.35 --device 0
```

转换支持按类别名称/aliases 重映射、像素边界裁剪、VOC 一基含端点坐标、语义连通组件及实例 mask。crowd/difficult 的忽略语义在 YOLO bbox txt 中不能保留，转换会提示取舍。写入工具默认保护已有图像/标签，只有显式 `--overwrite` 才覆盖。

TUM、BONN、WUST-SLAM 的位姿、轨迹或 rgb.txt 不能转换成目标框。先按时间戳/官方帧号同步 RGB 与真实 bbox/mask，按 `seq/rgb/frame.png` 等统一相对路径整理，再用转换脚本。语义 mask 中接触的同类实例会合并，需 instance mask 或人工拆框。没有真实标注时使用伪标签并补查 teacher 漏检；COCO 不含 box，脚本不会猜测其 COCO ID。伪标签不能冒充独立测试集的人工 ground truth。

## 推理和 SAM2 prompt

```powershell
python predict.py --model runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt --source ../Dynamic-SLAM-YOLO/images/val --device 0 --save --output runs/predict/prompts.jsonl
python predict.py --model runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt --source E:/video.mp4 --classes 0 --output runs/predict/video_boxes.jsonl
```

每帧 JSONL 含 `[height,width]`、原始像素 XYXY boxes、class IDs/names、confidence、帧序号；空检测输出空数组。视频/相机使用 streaming，不累积所有结果。以下函数只消费外部已初始化的 SAM2 predictor：

```python
from models.yolo11n_dg import load_model
from utils.box_prompt import boxes_to_sam2_prompts, predict_sam2_from_boxes

detector = load_model("runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt")
result = detector.predict(bgr_frame, device=0, verbose=False)[0]
prompts = boxes_to_sam2_prompts(result.boxes.xyxy, result.orig_shape)
# 下游建立 sam2_predictor；RGB 必须对应同一原始帧：
sam2_predictor.set_image(rgb_frame)
objects = predict_sam2_from_boxes(sam2_predictor, prompts, rgb_frame.shape[:2])
```

框不归一化，不重复 letterbox 逆变换；SAM2 自行处理其内部坐标变换。接口逐框 predict，兼容不同 SAM2 版本；没有框时不调用分割。

## 导出

```powershell
python export.py --model runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt --format onnx --imgsz 640 --dcn-export pytorch --opset 17
python export.py --model runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt --format onnx --imgsz 640 --dynamic --dcn-export pytorch --opset 17
python export.py --model runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt --format torchscript --imgsz 640 --dcn-export pytorch
# 仅在既有环境安装了兼容 TensorRT>=8.6 时执行；本机当前未安装：
python export.py --model runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt --format engine --device 0 --imgsz 640 --dcn-export pytorch --opset 17 --half
```

导出先自动融合所有 RepConv。`pytorch` 模式保留学习到的偏移和 softmax mask，使用 ONNX GridSample，不导出 opaque InternImage CUDA op。ONNX opset 至少 17；TensorRT 使用已有的 GridSample 支持并由 engine builder 实际验证，缺 TensorRT 直接给出异常，不触发自动安装。本机没有验证 engine 构建，不声称已经生成 TensorRT engine。

`--dcn-export torchvision` 可以导出 TorchScript 的 DCNv2 底层算子形式，仍然执行组共享的 DCNv3 采样数学；需要匹配的 torch/torchvision。它没有本工程提供的 ONNX symbolic 或 TensorRT plugin，不能直接用来生成标准 ONNX/engine。

`--dcn-export conv` 提供静态 depthwise 卷积近似，丢弃训练得到的偏移/mask；这不是等价融合。部署前必须重新微调和评估。可以使用 `python train.py --config configs/train-stable-fp32.yaml --dcn-backend conv --pretrained runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt --name yolo11n_dg_conv` 训练该近似结构，再导出。导出旁的 `.dg.json` 明确记录是否近似和所用后端。

输出为 anchor-free 原始检测张量 `[B,4+nc,N]`，前四个通道为解码 xywh，其余为类别分数，使用下游 YOLO NMS；不会把 bbox 输出误当 SAM2 mask。

## 实际验证与边界

```powershell
python -m pytest tests -q
python scripts/smoke_test.py
python val.py --weights runs/dynamic_yolo/smoke_full/weights/best.pt --baseline-weights yolo11n.pt --data runs/smoke_dataset/data.yaml --imgsz 128 --batch 2 --workers 0 --device cpu --warmup 2 --benchmark-runs 5 --project runs/smoke_eval --exist-ok
```

小样本验证使用真实数据的 8 张 train、4 张 val 副本、imgsz128、batch2、一个 epoch。torchvision 与纯 PyTorch 后端均完成 CUDA AMP 训练、best/last 保存、最终验证、CSV 和 TensorBoard 事件。其数值只说明流程可运行，不能作为完整数据集精度或公平消融结果；尚未进行 200 epoch 正式训练。

最新 CPU 回归测试 143 项全部通过，用时 9.12 秒，只有一个预期的 DCNv3 导出 TracerWarning，产物位于 `reports/pytest_nan_final/`。模块测试覆盖 BN 融合、DCNv3 非零偏移/非均匀调制前向与反向一致、DyHead 各注意力梯度；集成测试覆盖全部六消融的真实 loss、DFL/TaskAlignedAssigner、预训练 P2 迁移、保存/重载及融合一致，并覆盖 CUDA 预算、故障记录、安全 warmup、FP32 验证/保存/strip 和恢复时的状态及学习率处理。

2026-10-08 在当前环境还完成了实际 640 输入的 full/P2 CUDA AMP 小样本训练：16 张 train、4 张 val、batch4、nbs16、workers0、warmup0，一个 epoch 共 4 个训练 batch，COCO 预训练迁移 448 个张量。运行 `runs/dynamic_yolo/smoke_full_640_b4` 用时 14.2 秒，完成训练、重载 best 的最终验证，并保存 best/last、CSV 和 TensorBoard。实测峰值 allocated 1.7022 GiB、reserved 2.2949 GiB，OOM 和分配器重试次数均为零。它验证当前配置的训练/保存/验证功能，不能证明完整 25,740 张训练集或 200 epoch 的稳定性。

另一个 256 张 train、8 张 val 的同步诊断任务 `smoke_full_640_b4_64steps` 已完成 64/64 个训练 batch 和 epoch 验证，reserved 约 2.0742 GiB 且没有 OOM/重试；但重载 best 的最终验证在 `AutoBackend.warmup` 阶段的严格检查中失败：上游未初始化的 `torch.empty` dummy 输入产生非有限投影特征，在进入 DCNv3 采样前被拦截。保存的 best 所有 checkpoint 张量均有限，零输入的 64×64 CPU 前向也有限，支持预热输入问题的定位。这不能解释原任务第 3105 个训练 batch 的故障，不能把该任务标为完全通过。

预热补丁已加入并通过 6 项专项 CPU 测试：仅对含 DCNv3 的 PyTorch 模型或识别到 DCNv3 的 TorchScript 模型把人工 warmup 输入改为零，标准 baseline 路径和 NMS 预热流程保持原有行为。随后新的真实调试复跑 `runs/dynamic_yolo/smoke_full_640_b4_verified` 完整通过：256 张 train、8 张 val、64 个训练 batch，full/P2、640、batch4、nbs16、AMP、workers0、warmup0，并启用同步 CUDA 和数值检查；训练、epoch 验证、重载 best 的最终验证全部完成，用时 43.0 秒。峰值 allocated 1.7155 GiB、reserved 2.3086 GiB，训练 reserved 稳定在约 2.0645 GiB，OOM 和分配器重试次数均为零。best/last、保留优化器的 epoch0 checkpoint、CSV 和 TensorBoard 均保存。该结果确认了预热修复和 64-step 功能流程，仍未覆盖原故障发生时的第 3105 个 batch，也不代表完整数据集或 200 epoch 稳定性；原故障根因仍未确定。

完整检测器的静态 ONNX、TorchScript 和动态 ONNX 数值核对已通过。动态输入验证包含 `[1,3,96,160]`、`[2,3,128,160]`、`[1,3,192,256]`、`[1,3,640,640]`，学习到的 offset/mask 保留，所有 RepConv 已融合。对照容差为绝对 3e-4 加相对 2e-4；TorchScript 静态输出误差为零。报告见 `reports/deployment_validation.json`，测试产物在 `runs/deployment_verified/`，均来自小样本权重。

源码 ZIP 不包含数据集、COCO 权重和 runs 中的二进制，解压后放在已有 `Dynamic-SLAM-YOLO` 同级即可使用。当前工作目录中 `yolo11n.pt` 已从本机现有文件复制；若换目录，传 `--pretrained E:/yolo_train/yolo11n.pt` 或显式使用官方资产下载。完整逐文件文本为 `CODE_LISTING.md`，可用 `python scripts/bundle_project.py` 重新生成。

Windows/PyTorch 的 CUDA GridSample/deform-conv backward 没有完全确定性实现；seed0 固定初始化/数据随机性，上游会提示该限制。比较实验保持相同协议，建议多个 seed 后报告均值/方差。

## 实现依据和许可

- [目标论文页面](https://www.sciencedirect.com/science/article/pii/S0263224126026965)：Dg-YOLO-SAM 检测→SAM2 分割的上下文。
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) 与 [模型 YAML/自定义模块指南](https://docs.ultralytics.com/guides/model-yaml-config/)：YOLO11 模型和 parser 扩展约定。
- [InternImage 官方 DCNv3](https://github.com/OpenGVLab/InternImage/blob/master/classification/ops_dcnv3/functions/dcnv3_func.py)：规则网格、偏移和 mask 布局。
- [DynamicHead 官方实现](https://github.com/microsoft/DynamicHead)：尺度、空间、任务三种注意力。
- [COCO bbox evaluator](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)：面积 AP 和无 GT 的未定义值。
- [SAM2 image predictor](https://github.com/facebookresearch/sam2/blob/main/sam2/sam2_image_predictor.py)：图像像素框 prompt 接口。
- [ONNX GridSample](https://onnx.ai/onnx/operators/onnx__GridSample.html) 与 [TensorRT 8.6 GridSample API](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-861/api/c_api/classnvinfer1_1_1_i_grid_sample_layer.html)：可移植采样导出依据。

Ultralytics 使用 AGPL-3.0/商业许可；分发或商业使用此依赖及改进模型时应遵守其许可。可选官方扩展另遵守各自仓库许可。
