# 完整工程源码

## 项目文件

```text
README.md
requirements.txt
requirements-extra.txt
.gitignore
configs/augment.yaml
configs/data-indoor12.example.yaml
configs/data.yaml
configs/mask_classes.example.yaml
configs/sequence_split.example.yaml
configs/train-rtx3080ti.yaml
configs/train-stable-fp32.yaml
configs/train.yaml
configs/yolo11n-dg.yaml
datasets/dynamic/data.yaml
docs/cuda_training_failure.md
docs/nan_training_failure.md
export.py
models/__init__.py
models/dcnv3.py
models/dyhead.py
models/repconv.py
models/yolo11n_dg.py
predict.py
reports/checkpoint_nan_initial.json
reports/cuda_failure_20261007.json
reports/dataset_audit.json
reports/deployment_validation.json
reports/environment.json
reports/installed_torch_constraints.txt
reports/nan_recovery_summary.json
reports/validation_summary.json
scripts/__init__.py
scripts/audit_checkpoints.py
scripts/auto_label.py
scripts/bundle_project.py
scripts/check_environment.py
scripts/convert_dataset.py
scripts/run_ablations.ps1
scripts/setup_conda.ps1
scripts/smoke_test.py
scripts/verify_exports.py
scripts/verify_fp32_recovery.py
tests/test_checkpoint_audit.py
tests/test_checkpoint_precision.py
tests/test_cuda_diagnostics.py
tests/test_data.py
tests/test_deployment.py
tests/test_evaluation.py
tests/test_initialized_warmup.py
tests/test_integration.py
tests/test_modules.py
tests/test_resume_recovery.py
tests/test_training_runtime.py
train.py
utils/__init__.py
utils/box_prompt.py
utils/checkpoints.py
utils/common.py
utils/cuda_diagnostics.py
utils/data.py
utils/evaluation.py
val.py
```

以下逐文件给出完整内容，均为可执行文件和实际配置。

## README.md

````markdown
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
````

## requirements.txt

````text
# Keep the Conda-managed torch/torchvision/CUDA stack. No CUDA wheels are installed here.
# Verified: Python3.10.19 torch2.1.2+cu118 torchvision0.16.2+cu118 RTX3080Ti.
ultralytics==8.3.231
numpy>=1.23,<2
PyYAML>=6.0
Pillow>=9
opencv-python>=4.6
pycocotools>=2.0.7
tensorboard>=2.14
onnx>=1.14
onnxruntime>=1.16
ultralytics-thop>=2.0.18
pytest>=8,<9
````

## requirements-extra.txt

````text
# Supplemental tools only. setup_conda.ps1 preserves the installed CV/CUDA stack.
pycocotools>=2.0.7
tensorboard>=2.14
onnx>=1.14
onnxruntime>=1.16
pytest>=8,<9
````

## .gitignore

````
__pycache__/
*.pyc
.cache/
.ultralytics/
Ultralytics/
.pytest_cache/
runs/
*.pt
*.onnx
*.engine
*.torchscript
*.zip
datasets/dynamic/images/
datasets/dynamic/labels/
````

## configs/augment.yaml

````yaml
# Optional overrides: python train.py --set mosaic=0.2 --set mixup=0.05
mosaic: 0.30
mixup: 0.05
hsv_h: 0.015
hsv_s: 0.50
hsv_v: 0.30
fliplr: 0.50
flipud: 0.0
scale: 0.40
translate: 0.10
degrees: 0.0
shear: 0.0
perspective: 0.0
close_mosaic: 10
````

## configs/data-indoor12.example.yaml

````yaml
# Example only. Existing Dynamic-SLAM-YOLO labels contain person/cat/dog ONLY.
# Do not point this at the existing 3-class dataset without relabeling class IDs.
path: ../datasets/dynamic
train: images/train
val: images/val
nc: 12
names:
  0: person
  1: bicycle
  2: car
  3: motorcycle
  4: bus
  5: truck
  6: cat
  7: dog
  8: box
  9: laptop
  10: chair
  11: table
````

## configs/data.yaml

````yaml
# Paths resolve relative to THIS YAML, not Ultralytics' global datasets_dir.
path: ../../Dynamic-SLAM-YOLO
train: images/train
val: images/val
nc: 3
names:
  0: person
  1: cat
  2: dog
````

## configs/mask_classes.example.yaml

````yaml
# Semantic mask pixel value -> target class name. 0 is background, left unmapped.
1: person
2: cat
3: dog
````

## configs/sequence_split.example.yaml

````yaml
# Replace these with actual sequence folder names. A sequence cannot cross splits.
train:
  - tum_freiburg3_walking_xyz
  - bonn_balloon_train
val:
  - tum_freiburg3_walking_halfsphere
  - bonn_balloon_validation
````

## configs/train-rtx3080ti.yaml

````yaml
# Local 12 GiB starting point; 200-epoch stability is not established by a smoke test.
# Inherits optimizer, schedule, augmentations and the full P2 architecture.
extends: configs/train.yaml
batch: 4
nbs: 16  # standard warmup ramps; accumulation reaches 4 afterwards
workers: 2
imgsz: 640
name: yolo11n_dg_b4
dg_runtime:
  dcn_backend: torchvision
  cuda_memory_fraction: 0.85  # caps the allocator, not all driver/other process allocations
  memory_log_interval: 100
  cuda_debug: false
````

## configs/train-stable-fp32.yaml

````yaml
# Recovery from the audited finite epoch20.pt checkpoint in the local b4 run.
# Preserve 640/full/P2, batch4/nbs16 and the existing 200-epoch cosine schedule.
# AMP is disabled and the base LR is deliberately reduced, so this is a changed
# stability protocol, not a bitwise continuation of the original experiment.
extends: configs/train.yaml
batch: 4
nbs: 16
workers: 2
imgsz: 640
amp: false
lr0: 0.0003
name: yolo11n_dg_b4_recovered_fp32
dg_runtime:
  dcn_backend: torchvision
  cuda_memory_fraction: 0.85
  memory_log_interval: 100
  cuda_debug: false
  # Check DCN values without making every CUDA operation synchronous.
  dcn_debug_checks: true
  # Stock Ultralytics resume discards amp/lr0 overrides. DgTrainer explicitly
  # restores these after checkpoint arguments and optimizer state are loaded.
  resume_overrides:
    amp: false
    lr0: 0.0003
  # Fork output files; do not overwrite the failed run or its CSV/logs.
  resume_name: yolo11n_dg_b4_recovered_fp32
````

## configs/train.yaml

````yaml
model: configs/yolo11n-dg.yaml
pretrained: yolo11n.pt
data: configs/data.yaml
imgsz: 640
epochs: 200
batch: 16
nbs: 16  # batch=8 -> accumulation=2 after the standard warmup ramp
optimizer: AdamW
lr0: 0.001
lrf: 0.01
weight_decay: 0.0005
momentum: 0.937
warmup_epochs: 3
cos_lr: true
amp: true
patience: 50
workers: 8
seed: 0
device: '0'
save_period: 10
project: runs/dynamic_yolo
name: yolo11n_dg
save: true
plots: true
val: true
fraction: 1.0
tensorboard: true
mosaic: 0.30
mixup: 0.05
hsv_h: 0.015
hsv_s: 0.50
hsv_v: 0.30
fliplr: 0.50
flipud: 0.0
scale: 0.40
translate: 0.10
degrees: 0.0
shear: 0.0
perspective: 0.0
close_mosaic: 10
````

## configs/yolo11n-dg.yaml

````yaml
# Full YOLO11n RepConv + DCNv3 + DyHead + P2 detector, nc overridden from data.yaml.
nc: 3
scale: n
scales:
  n: [0.50, 0.25, 1024]
dg:
  repconv: true
  dcnv3: true
  dyhead: true
  p2: true
  backend: auto
  groups: 4
  hidden: 64
  blocks: 1
# [from, repeats, module, args]; channels here precede width scaling.
backbone:
  - [-1, 1, Conv, [64, 3, 2]]
  - [-1, 1, Conv, [128, 3, 2]]
  - [-1, 2, C3k2, [256, false, 0.25]]
  - [-1, 1, RepConv, [256, 3, 2]]
  - [-1, 2, DCNv3_C3k2, [512, false, 0.25, 1, true, 4, auto]]
  - [-1, 1, RepConv, [512, 3, 2]]
  - [-1, 2, DCNv3_C3k2, [512, true, 0.5, 1, true, 4, auto]]
  - [-1, 1, RepConv, [1024, 3, 2]]
  - [-1, 2, DCNv3_C3k2, [1024, true, 0.5, 1, true, 4, auto]]
  - [-1, 1, SPPF, [1024, 5]]
  - [-1, 2, C2PSA, [1024]]
head:
  - [-1, 1, nn.Upsample, [null, 2, nearest]]
  - [[-1, 6], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, false]]
  - [-1, 1, nn.Upsample, [null, 2, nearest]]
  - [[-1, 4], 1, Concat, [1]]
  - [-1, 2, C3k2, [256, false]]
  - [-1, 1, nn.Upsample, [null, 2, nearest]]
  - [[-1, 2], 1, Concat, [1]]
  - [-1, 2, C3k2, [128, false]]  # 19 P2 /4
  - [-1, 1, RepConv, [128, 3, 2]]
  - [[-1, 16], 1, Concat, [1]]
  - [-1, 2, C3k2, [256, false]]  # 22 P3 /8
  - [-1, 1, RepConv, [256, 3, 2]]
  - [[-1, 13], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, false]]  # 25 P4 /16
  - [-1, 1, RepConv, [512, 3, 2]]
  - [[-1, 10], 1, Concat, [1]]
  - [-1, 2, C3k2, [1024, true]]  # 28 P5 /32
  - [[19, 22, 25, 28], 1, DyDetect, [nc, 64, 1, 4, auto]]
````

## datasets/dynamic/data.yaml

````yaml
# Standard YOLO-layout entrypoint, referencing the actual dataset without copying it.
path: ../../../Dynamic-SLAM-YOLO
train: images/train
val: images/val
nc: 3
names:
  0: person
  1: cat
  2: dog
````

## docs/cuda_training_failure.md

````markdown
# 2026-10-07 CUDA 训练中断记录

本次证据表明显存压力需要优先处理，但尚不能确定根因。失败任务在第一轮 `3105/3218` 个 batch、约 96% 处报告 `CUDA error: unknown error`，没有完成第一轮验证或保存 epoch checkpoint。此次排查没有更换 CUDA、PyTorch、torchvision 或 Conda 环境，也没有自动重新启动 200 轮训练。

失败任务目录是 `runs/dynamic_yolo/yolo11n_dg`。其中 `args.yaml`、`environment.json` 和 `training.log` 记录了如下配置：

| 项目 | 失败任务的实际设置 |
| --- | --- |
| 模型 | full，RepConv / DCNv3 / DyHead / P2 均开启 |
| 输入尺寸 | 640 |
| 物理 batch / nominal batch | 8 / 16，warmup 后约累积 2 次 |
| AMP / workers | true / 8 |
| DCNv3 backend | auto，官方 CUDA 扩展不可用后尝试 fallback |
| 训练开始 / 错误日志 | 2026-10-07 09:00:32 / 09:20:07，本机日志时间 |
| 终端最后进度 | 第一轮 3105/3218，GPU_mem 14.4G；来自用户提供的终端记录 |

本机使用现有 `yolov11` Conda 环境：Python 3.10.19、PyTorch `2.1.2+cu118`、torchvision `0.16.2+cu118`、Ultralytics `8.3.231`，GPU 为 12 GiB 的 RTX 3080 Ti。此次检查读到的驱动版本为 `610.60`；此前工程验证报告中的驱动为 `595.95`。版本变化本身不能证明它导致了训练失败。

`GPU_mem` 的单位和含义尤其需要区分。本机 Ultralytics `trainer._get_memory()` 调用 `torch.cuda.memory_reserved()`，再除以 `2**30`。所以 `14.4G` 表示约 **14.4 GiB 的 PyTorch 分配器保留量**，包括未被当前张量使用的缓存；它并非 14.4 GiB 的专用物理显存实时占用。实时张量占用应查看 `memory_allocated()`，两者可结合 `max_memory_allocated()`、`max_memory_reserved()` 和 `memory_summary()` 分析。[PyTorch 2.1 内存管理说明](https://docs.pytorch.org/docs/2.1/notes/cuda.html#memory-management)。

这个保留量已经超过 GPU 的 12 GiB 专用显存容量，需要降低训练内存压力。Windows NVIDIA 驱动支持在显存不足时回退至系统内存，可能带来明显的性能下降，因此超过专用显存的分配记录并非不可能。但是，当前没有失败时刻的 dedicated/shared GPU memory 采样，不能断言这次一定发生了系统内存回退。[NVIDIA 系统内存回退说明](https://nvidia.custhelp.com/app/answers/detail/a_id/5490/kw/caching/related/1)。Windows 任务管理器的 GPU 性能页可区分专用显存和共享 GPU 内存；其数据来自 Windows 的 GPU 调度器及内存管理器，并覆盖 CUDA 工作负载。[Microsoft GPU 内存计数说明](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/)。

CUDA 官方定义中，unknown error、out of memory 和 launch timeout 是不同错误。`unknown error` 只能表明发生了未具体分类的内部错误，不能据此认定是 OOM 或 TDR。[CUDA 11.8 错误定义](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-driver-api/group__CUDA__TYPES.html)。

当前小规模 CUDA 前向和反向检查通过，说明 CUDA 并非持续完全不可用，但不能代表 640 分辨率完整模型的长时间训练稳定性。排查还读取了 2026-10-07 09:10–09:25 的 76 条 System 事件，没有找到与 `Display`、`nvlddmkm`、WHEA 或事件 4101 匹配的记录，也没有发现对应的 Kernel/WER 报告。这降低了已有证据对“记录到的驱动重置”的支持，但不排除未记录的 GPU 故障。Windows TDR 会尝试重置 GPU，并可能产生事件查看器记录，需要与故障时间对应，而不能只看 CUDA 报错推断。[Microsoft TDR 说明](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/timeout-detection-and-recovery)。

失败任务的 `weights` 目录为空，不能对该任务执行 `--resume .../last.pt`。重新运行应使用新的 `--name`，保留原始日志。现有 COCO 预训练权重仍可用于新的微调任务。

下一次先使用本机预设，保留 640 输入和全部模型模块，通过物理 batch 4、nominal batch 16、workers 2、显式 torchvision backend 和 0.85 分配器预算降低压力：

```powershell
conda activate yolov11
Set-Location E:\VSLAM_ZHL\dg_yolo
python train.py --config configs/train-rtx3080ti.yaml --name yolo11n_dg_b4
```

`cuda_memory_fraction=0.85` 对 12 GiB 设备设置约 10.2 GiB 的 PyTorch 缓存分配器上限，使超过预算的分配明确报告 OOM。它不会限制桌面、其他进程或所有直接 CUDA 库分配，因此不是稳定性保证。[PyTorch 分配器预算 API](https://docs.pytorch.org/docs/2.1/generated/torch.cuda.set_per_process_memory_fraction.html)。nominal batch 16 通过梯度累积实现，warmup 会从 1 逐步增加累积次数；BatchNorm 每次仍只看到物理 batch 4。

如仍有明显内存压力，进一步减少物理 batch，保持模型结构和分辨率：

```powershell
python train.py --config configs/train-rtx3080ti.yaml --batch 2 --accumulate 8 --name yolo11n_dg_b2
```

如果低 batch 仍出现 unknown error，使用独立任务名进行有限调试运行：

```powershell
python train.py --config configs/train-rtx3080ti.yaml --cuda-debug --fraction 0.02 --workers 0 --name debug_cuda_b4
```

`--cuda-debug` 在 CUDA 工作开始前启用 `CUDA_LAUNCH_BLOCKING=1`，便于让错误更接近最初失败的算子暴露；它用于定位，不建议作为正式训练的默认设置。`--fraction 0.02` 只取约 2% 的训练集，不能替代完整训练或证明长期稳定；当前固定 seed 和 deterministic 设置便于复现。[PyTorch 异步 CUDA 执行说明](https://docs.pytorch.org/docs/2.1/notes/cuda.html#asynchronous-execution)。

新的训练诊断在运行目录保存 `cuda_memory.jsonl`、`cuda_memory_summary.json` 和异常时的 `failure.json`。`failure.json` 记录阶段、batch、完整 traceback 和最后缓存的内存采样，避免 CUDA context 已失效时继续调用 CUDA 查询而覆盖原始异常。`--memory-log-interval` 控制采样间隔；本机预设为每 100 个 batch 采样。`--cuda-debug` 也启用 DCNv3 数值检查，帮助定位非有限偏移、mask 或特征。DCNv3 的致命 GPU 执行错误会直接传播；backend 的自动回退只用于算子确实不可用的情况，不能把已经失效的 CUDA context 交给另一个 backend 继续执行。最终验证 batch 限制在训练 batch 以内，训练与验证阶段分别记录，故障日志清理失败不会覆盖最初的异常。

纯 PyTorch backend 可用于隔离 torchvision 原生算子的错误，但并不是默认的省显存方案。当前 `grid_sample` 实现会显式生成 `B*C*H*W*K` 的 FP32 采样张量。例如 P2 的 batch 8、64 通道、160×160 特征和 9 个采样点，仅这一张量就约 450 MiB，尚未计入反向传播和其他中间张量。必要时应在低 batch 下单独对比 `--dcn-backend pytorch`，并依据实测峰值选择。

本次处理不调整 TDR 注册表。Microsoft 明确将相关注册表键限定于驱动开发测试，并建议终端用户不要修改这些键。[Microsoft TDR 调试键说明](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/tdr-registry-keys)。当前也没有证据要求重新安装或选择 CUDA 版本。

2026-10-08 已完成第一次实际 640 分辨率功能验证。`runs/dynamic_yolo/smoke_full_640_b4` 使用真实数据的 16 张 train、4 张 val 副本、full/P2、torchvision DCNv3、CUDA AMP、batch4、nbs16、workers0、warmup0，训练一个 epoch 共 4 个 batch，预训练迁移 448 个张量。训练、epoch 验证、保存 best/last、重载 best 的最终验证、CSV 和 TensorBoard 均完成，总用时 14.2 秒。`cuda_memory_summary.json` 记录峰值 allocated 为 1.702169 GiB、reserved 为 2.294922 GiB，OOM 和分配器重试次数均为零。

第二个同步诊断任务 `runs/dynamic_yolo/smoke_full_640_b4_64steps` 使用 256 张 train、8 张 val、batch4、nominal16、640 和全部模块，已完成 64/64 个训练 batch 及 epoch 验证，reserved 约 2.0742 GiB，峰值 allocated 约 1.72555 GiB，没有 OOM 或分配器重试。但它在重载 best 后的最终验证预热阶段失败：严格 DCNv3 检查发现非有限的 projected features，错误发生在采样算子之前。核对本机 Ultralytics 8.3.231 源码，`AutoBackend.warmup` 使用未初始化的 `torch.empty` dummy 输入；该预热输入问题已经定位。保存的 best 中没有非有限 checkpoint 张量，使用零输入的 64×64 CPU 前向也产生有限输出，为预热输入问题提供进一步支持。本记录没有把第二个任务标为完全通过。

已加入 warmup 输入补丁并通过 6 项专项 CPU 测试：仅对含 DCNv3 的 PyTorch 模型，或识别到 DCNv3 的 TorchScript 模型，将人工预热输入改为零；标准 baseline 和既有 NMS 预热逻辑保持原有行为。最终完整 CPU 回归为 96 项通过，用时 8.13 秒，只有一个预期的导出 TracerWarning。

补丁之后的实际 GPU 复跑 `runs/dynamic_yolo/smoke_full_640_b4_verified` 已完整通过。它使用 256 张 train、8 张 val、full/P2、640、batch4、nominal16、AMP、workers0、warmup0，并开启同步 CUDA 和 DCNv3 数值检查；64 个训练 batch、epoch 验证、best 重载后的最终验证均完成。总用时 43.0 秒，峰值 allocated 1.715538 GiB、reserved 2.308594 GiB，训练 reserved 稳定在约 2.064453 GiB，OOM 和分配器重试次数均为零。best/last 各为 6,941,872 bytes，另保存保留优化器的 epoch0 checkpoint、TensorBoard 和 CSV。

这个验证预热问题与原任务第一轮第 3105 个训练 batch 的 unknown error 发生于不同阶段，不能用它直接确认原故障根因。第一次功能验证覆盖 4 个训练 batch；第二次保留为最终验证失败的历史记录；修复后的第三次完整通过 64 个训练 batch 及最终验证。64 个 batch 仍未覆盖原来第 3105 个 batch 的故障时刻，也不能证明完整 25,740 张训练集或 200 轮的长期稳定性。原故障根因保持未确认，调查没有启动完整 200 轮任务。
````

## docs/nan_training_failure.md

````markdown
# 2026-10-09 NaN/Inf 与 checkpoint 恢复记录

这次 `runs/dynamic_yolo/yolo11n_dg_b4` 的问题已有明确的 checkpoint 证据：`last.pt`、`best.pt` 以及较新的周期权重含有 **BatchNorm 的 `running_var=Inf`**。被检查的可训练参数和优化器张量全部有限。因此错误中的 “NaN/Inf weights” 不能理解为所有卷积参数已经损坏；上游恢复检查会同时检查模型参数和 buffer。

用户终端在第 46 轮出现 NaN/Inf；`last.pt` 保存的零基 epoch 是 44，表示完成第 45 轮。2026-10-09 10:42:30 的日志先给出全零验证指标，再尝试从 `last.pt` 恢复，随后因非有限模型状态而停止。`failure.json` 缓存的峰值 allocated 为 3.3911 GiB、reserved 为 6.5996 GiB，OOM 与分配器重试为零；它与此前第一轮 `3105/3218` 的 CUDA unknown error 是两个不同事件。

## 已检查的真实权重

原始只读审计保存在 [checkpoint_nan_initial.json](../reports/checkpoint_nan_initial.json)。没有覆盖或修补这些文件。

| 文件 | 零基 epoch / 已完成轮数 | 模型状态结果 | 恢复用途 |
| --- | --- | --- | --- |
| `epoch0.pt` | 0 / 1 | 全部有限 | 较早备选 |
| `epoch10.pt` | 10 / 11 | 全部有限 | 较早备选 |
| `epoch20.pt` | 20 / 21 | 全部有限 | 当前最近的可用恢复点 |
| `epoch30.pt` | 30 / 31 | `model.20.conv1.bn.running_var` 有 3 个 Inf | 不恢复 |
| `best.pt` | 33 / 34 | 同一 running_var 有 3 个 Inf | 不恢复，也不用于正式评估 |
| `epoch40.pt` | 40 / 41 | 3 个 BN buffer 含 Inf | 不恢复 |
| `last.pt` | 44 / 45 | 3 个 BN buffer 含 Inf | 不恢复 |

`last.pt` 中的非有限位置分别是 `model.10.m.0.ffn.0.bn.running_var`（2 个）、`model.20.conv1.bn.running_var`（3 个）、`model.23.conv1.bn.running_var`（1 个）。最近有限的 `epoch20.pt` 中，`model.20.conv1.bn.running_var` 的最大值为 **64864**，已经接近 FP16 最大有限值 **65504**。原始 checkpoint 的 EMA 以 FP16 保存。

## 能确认的数值机制与尚未确认的触发点

本机安装的 Ultralytics `8.3.231` 在训练验证时选择 `trainer.ema.ema`，AMP 开启后会对它原地调用 `model.half()`，验证结束再调用 `model.float()`。此外，`save_model()` 把 EMA 的副本转为 half，并将优化器 FP32 状态张量转为 half 后写盘；该版本仅排除 `step`。转回 float 只能改变 dtype，不能还原已经溢出的 Inf 或已经舍入的有效位。保存的坏权重与旧版本的 FP16 buffer 路径一致，最近有限权重的大 running_var 为这一风险提供了实证。依据是本机锁定版本源码和 [Ultralytics v8.3.231 trainer 源码](https://raw.githubusercontent.com/ultralytics/ultralytics/v8.3.231/ultralytics/engine/trainer.py)。

FP16 能表示的最大有限值为 65504；有限的 FP32 值转为 half 仍可能溢出。PyTorch GradScaler 在梯度含 NaN/Inf 时跳过优化器 step，它不是所有前向特征、BatchNorm 运行统计量或 EMA 状态的保护器。这一限制不能仅靠降低 loss scale 解决。[PyTorch 2.1 AMP 文档](https://docs.pytorch.org/docs/2.1/amp.html)。

当前证据确认了 **坏 checkpoint 中的非有限 buffer** 和 **有损 FP16 转换机制**，但没有保存故障前的每个 FP32 中间状态，仍不能断言第 46 轮原始 loss 首次 NaN 的唯一来源。BN 方差持续升高的最初原因也需要继续观察；没有据此认定 torchvision CUDA 算子、驱动、数据或 OOM 是根因。当前未版本化的 Ultralytics 在线文档已包含不同实现，不应把它直接当作 `8.3.231` 的行为证据。

## 修复与恢复协议

本工程为锁定版本提供 FP32 保护：训练验证期间临时将 `trainer.amp` 设为 false，使整个验证过程使用 FP32，保持 EMA 参数与 buffer 的 FP32 状态；验证结束恢复训练 AMP 设置。训练 checkpoint 保留 FP32 模型状态及优化器状态，并在写盘前检查有限性；最终 strip 清除优化器等训练状态，同时保留 FP32 模型。发现坏 checkpoint 时停止，避免覆盖最后可用文件。此保护适用于本工程的所有 `DgDetectionTrainer` 模式，包括 baseline 和各消融，不通过修改 Conda 的 site-packages 实现。

恢复预设 [train-stable-fp32.yaml](../configs/train-stable-fp32.yaml) 使用完整 RepConv/DCNv3/DyHead/P2、640、batch4、nbs16、workers2、显式 torchvision 后端，关闭 AMP，将基础 LR 从 `.001` 降至 `.0003`，保留 `.85` 分配器预算。DCNv3 数值检查单独开启，不默认设置 `CUDA_LAUNCH_BLOCKING=1`。这些是稳定性调整；降低 LR 不代表已经确认原 LR 是根因。

```powershell
conda activate yolov11
Set-Location E:\VSLAM_ZHL\dg_yolo
python train.py --config configs/train-stable-fp32.yaml --resume runs/dynamic_yolo/yolo11n_dg_b4/weights/epoch20.pt --resume-name yolo11n_dg_b4_recovered_fp32
```

正式任务已于 **2026-10-09 15:18:59 +08:00** 在后台启动，Conda PID为17808，运行目录是 `runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32`。启动记录、源 checkpoint 的哈希与备份、stdout/stderr 位于本机 `runs/launches/fp32-recovery-20261009-151859/`，实时记录见 [本机训练输出](../runs/launches/fp32-recovery-20261009-151859/stdout.log)。截至15:20，真实训练header确认从第22轮恢复至200轮，使用全量25,740张train、2,860张val、workers2；已完成至少95个训练batch，loss有限，终端GPU_mem约3.48G。它证明正式恢复已进入训练，未证明完成200轮；任务仍在运行时无需重复执行上述命令。后续评估、预测和导出必须等待新任务生成并通过有限性检查的新权重。

恢复从已完成第 21 轮之后继续，即终端第 **22/200** 轮；保留 checkpoint 的模型、EMA、优化器动量和 epoch 进度。配置中的 `resume_overrides` 显式恢复 `amp=false`，并在加载优化器后重设基础 LR 及其参数组/调度器基准。原 200 轮 cosine 进度继续，学习率幅度按新的 `.0003` 调整，因此不是原始 AMP 日程的逐位连续实验。恢复产生新的目录，不向原失败目录的 CSV、日志和权重写入；新 CSV 从第 22 轮记录。

原生 Ultralytics `8.3.231` 的 `check_resume()` 只保留少数覆盖项；仅追加 `--no-amp --lr0 .0003` 会被 checkpoint 参数覆盖，不能作为可靠恢复方案。本工程使用受限的恢复覆盖逻辑，且在恢复前检查完整模型/优化器状态。[锁定版本恢复源码](https://raw.githubusercontent.com/ultralytics/ultralytics/v8.3.231/ultralytics/engine/trainer.py)。

`epoch20.pt` 的原始半精度量化已经发生，转为 FP32 无法恢复丢失的精度，但其状态目前全部有限且仍有优化器，可作为已审核恢复点。不能对坏的 `last.pt`/`best.pt` 仅调用 `.float()` 后继续，也不能用 `nan_to_num` 或随意替换 running_var 伪造已修复权重。若需要从更早的 `epoch10.pt` 恢复，应另用任务名并记录选择。

## 验证范围

本次完整 CPU 回归已通过：143 项测试、一个预期的 DCNv3 导出 TracerWarning，用时 9.12 秒；测试产物保存在 `reports/pytest_nan_final/`。测试覆盖 FP32 验证、checkpoint 保存/strip、坏 checkpoint 拒绝、恢复参数覆盖以及优化器/EMA 状态与 LR 调度处理。

真实 GPU 恢复探针已成功退出，报告状态为 `passed`，总用时 35.604 秒。输出目录为 `runs/recovery_probe/fp32_resume_probe`，精简结果见 [nan_recovery_summary.json](../reports/nan_recovery_summary.json)；本机详细逐张量报告为 [fp32_recovery_validation.json](../reports/fp32_recovery_validation.json)，详细报告不随源码包分发。

该探针使用真实数据的 256 张 train、8 张 val（40 个实例），完整 RepConv/DCNv3/DyHead/P2、640、batch4、nbs16、累积4、workers0、AMP=false，共完成64个训练 batch，随后完成 epoch 验证、保存以及重载 best 的最终验证。启动检查确认 `start_epoch=21`（第22/200轮）、200轮 cosine 进度、EMA updates=38342；439项优化器状态和 EMA 恢复值与原 checkpoint 匹配，调度器基础 LR 已重设为 `.0003`。保存的 scaler 在 AMP 关闭时不参与更新。原始 `epoch20.pt` 的 SHA256 前后相同。

| 诊断项目 | 真实结果 |
| --- | --- |
| 训练 box / cls / DFL loss | 1.2595123 / 1.4112853 / 1.4135696，全部有限 |
| 8张小验证集 P / R | .96124 / .54050 |
| 8张小验证集 mAP50 / mAP50-95 | .61930 / .43147 |
| epoch 验证 / best 重载最终验证 | 均完成，`half=false` |
| 峰值 allocated / reserved | 2.52689 / 3.18164 GiB |
| OOM / 分配器重试 | 0 / 0 |
| `epoch21.pt` 周期 checkpoint | 模型参数/buffer 及优化器浮点状态均为有限 FP32 |
| 最终 `best.pt`、`last.pt` | 模型参数/buffer 均为有限 FP32；已 strip 优化器 |

探针仅在副本中把已加载的 best_fitness 设为 -1，确保小测试一定生成 best.pt；原值在报告中记录，原 checkpoint 没有被修改。该诊断安排不用于正式恢复。以上 P/R/AP 来自8张小验证集，不能代表全量2860张验证集精度；64个 batch 只验证恢复、训练、验证与保存流程，不能证明原第46轮故障已经在长期训练中完全消除，或证明200轮稳定性。正式恢复仍应观察 `cuda_memory.jsonl`、训练/验证 loss、BN buffer 范围和新 checkpoint 有限性。

本次保持 Conda `yolov11`、PyTorch `2.1.2+cu118`、torchvision `0.16.2+cu118`、CUDA runtime 11.8、Ultralytics `8.3.231`。没有重新安装 CUDA、升级 PyTorch 或改动驱动/TDR 注册表。
````

## export.py

````python
"""Fuse RepConv and export a trained detector with explicit DCNv3 semantics."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import re
from typing import Any

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from models.dcnv3 import DCNv3
from models.yolo11n_dg import fuse_repconv, load_model
from utils.common import ensure_conda, resolve_path

LOGGER = logging.getLogger("dg_yolo.export")


def configure_export(model: Any, dcn_mode: str, export_format: str, opset: int) -> int:
    """Prepare a torch model in-place and return its number of DCNv3 layers."""
    modules = list(model.modules())
    deformable = [module for module in modules if isinstance(module, DCNv3)]
    if deformable and export_format in {"onnx", "engine"} and dcn_mode == "pytorch" and opset < 17:
        raise ValueError("Exact DCNv3 uses ONNX GridSample and requires --opset >= 17.")
    if deformable and export_format == "engine" and dcn_mode == "torchvision":
        raise ValueError(
            "This project does not install a TensorRT deformable-convolution plugin. "
            "Export exact DCNv3 with --dcn-export pytorch and TensorRT >= 8.6, or explicitly choose "
            "--dcn-export conv and fine-tune/re-evaluate the approximate model."
        )
    if deformable and dcn_mode == "conv":
        LOGGER.warning(
            "DCNv3 -> static convolution removes learned offsets and modulation. "
            "This is an APPROXIMATION, not an equivalent fusion. Fine-tune the conv "
            "variant and validate accuracy before deploying it."
        )
    if deformable and dcn_mode == "torchvision" and export_format == "onnx":
        raise ValueError(
            "torchvision deform_conv2d has no standard ONNX exporter in this project. "
            "Choose --dcn-export pytorch for exact standard ONNX GridSample export. "
            "The torchvision mode can be used for TorchScript with matching torch/torchvision."
        )
    model.eval()
    for module in deformable:
        module.set_export_mode(dcn_mode)
    fuse_repconv(model)
    return len(deformable)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Trained best.pt or last.pt checkpoint.")
    parser.add_argument("--format", choices=["onnx", "torchscript", "engine"], default="onnx")
    parser.add_argument("--dcn-export", choices=["pytorch", "torchvision", "conv"], default="pytorch",
                        help="pytorch: exact GridSample; torchvision: TorchScript operator; conv: approximation.")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--simplify", action="store_true", help="Requires explicitly installed onnxslim.")
    parser.add_argument("--workspace", type=float, default=None, help="TensorRT workspace in GiB.")
    parser.add_argument("--output-metadata", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ensure_conda()
    trt_version: tuple[int, ...] | None = None
    if args.format == "engine":
        try:
            import tensorrt
        except ImportError as exc:
            raise RuntimeError(
                "TensorRT is absent from the selected Conda environment. Install a "
                "TensorRT build compatible with this machine's existing CUDA/runtime; "
                "this exporter never selects or reinstalls a CUDA toolkit."
            ) from exc
        if args.device == "cpu":
            raise ValueError("TensorRT requires a CUDA device; pass --device 0.")
        trt_version = tuple(int(value) for value in re.findall(r"\d+", tensorrt.__version__)[:2])
        LOGGER.info("Using installed TensorRT %s; engine construction must validate operator support.", tensorrt.__version__)
    if args.format in {"onnx", "engine"}:
        try:
            import onnx  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("ONNX export requires onnx in the active Conda environment.") from exc
    model = load_model(args.model)
    count = configure_export(model.model, args.dcn_export, args.format, args.opset)
    if count and trt_version is not None and args.dcn_export == "pytorch" and trt_version < (8, 6):
        raise RuntimeError("Exact GridSample TensorRT export is enabled only for TensorRT >= 8.6.")
    export_args: dict[str, Any] = {
        "format": args.format,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "dynamic": args.dynamic,
        "half": args.half,
        "simplify": args.simplify,
        "opset": args.opset,
        "nms": False,  # Raw anchor-free detections; apply normal YOLO NMS at the consumer.
    }
    if args.workspace is not None:
        export_args["workspace"] = args.workspace
    artifact = model.export(**export_args)
    output = resolve_path(args.output_metadata) if args.output_metadata else Path(f"{artifact}.dg.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "checkpoint": str(Path(args.model).resolve()),
        "artifact": str(artifact),
        "format": args.format,
        "dcn_mode": args.dcn_export,
        "dcn_count": count,
        "dcn_approximate": count > 0 and args.dcn_export == "conv",
        "repconv_fused": True,
        "opset": args.opset,
        "postprocess": "YOLO anchor-free output; external NMS required",
        "precision": "fp16" if args.half else "fp32",
    }
    output.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Exported %s; deployment metadata: %s", artifact, output)


if __name__ == "__main__":
    main()
````

## models/__init__.py

````python
"""Dg-YOLO custom modules; import registration before loading custom checkpoints."""
````

## models/dcnv3.py

````python
"""DCNv3 with official, torchvision and differentiable portable sampling backends.

All backends share group offsets and K-normalized masks. Unlike DCNv2, there is
no learned weight per kernel point: learned 1x1 projections mix the channels.
The InternImage convention is x-major sampling order and (x, y) offsets;
``offset_scale`` scales both the regular dilation grid and the learned offsets.
"""
from __future__ import annotations

import copy
import importlib
import inspect
import logging
import os
from functools import lru_cache
from typing import Callable, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from ultralytics.nn.modules.block import C3k2

LOGGER = logging.getLogger(__name__)
BACKENDS = {"auto", "official", "torchvision", "pytorch", "conv"}


class _BackendUnavailableError(RuntimeError):
    """An operator was not loaded or dispatched; no failed CUDA launch to retry."""


def _is_cuda_execution_error(error: BaseException) -> bool:
    message = str(error).lower()
    return isinstance(error, torch.cuda.OutOfMemoryError) or any(marker in message for marker in (
        "cuda error:", "out of memory", "illegal memory access", "device-side assert",
        "device side assert", "cublas_status", "cudnn_status", "unspecified launch failure",
    ))


def _backend_is_unavailable(error: BaseException) -> bool:
    """Only positively identified availability failures permit an auto fallback.

    CUDA errors can be asynchronous. An unknown error or failed launch may leave
    the context unusable, and OOM retries can increase peak memory. Preserve those
    original exceptions rather than attempting another CUDA sampling operator.
    """
    if _is_cuda_execution_error(error):
        return False
    message = str(error).lower()
    if isinstance(error, (_BackendUnavailableError, NotImplementedError)):
        return True
    unavailable_markers = (
        "couldn't load custom c++ ops",
        "could not run 'torchvision::deform_conv2d' with arguments from",
        "no such operator torchvision::deform_conv2d",
        "operator torchvision::deform_conv2d does not exist",
        "not compiled with cuda support",
        "not compiled with gpu support",
    )
    if isinstance(error, RuntimeError):
        return any(marker in message for marker in unavailable_markers)
    # Installed official wrappers may expose an unsupported forward ABI.
    return isinstance(error, TypeError) and "forward() takes" in message and "positional argument" in message


@lru_cache(maxsize=1)
def _official_function() -> Optional[type]:
    """Discover already installed InternImage code; never compile or install it.

    An official checkout can be exposed via PYTHONPATH. A nonstandard package
    may be selected using DG_DCNV3_FUNCTION=package.module:DCNv3Function.
    """
    candidates = ["ops_dcnv3.functions:DCNv3Function", "ops_dcnv3.functions.dcnv3_func:DCNv3Function"]
    if os.environ.get("DG_DCNV3_FUNCTION"):
        candidates.insert(0, os.environ["DG_DCNV3_FUNCTION"])
    for path in candidates:
        try:
            module_name, attr = path.split(":", 1)
            function = getattr(importlib.import_module(module_name), attr)
            if callable(getattr(function, "apply", None)):
                return function
        except (ImportError, OSError, AttributeError, ValueError):
            continue
        except RuntimeError as exc:
            if _is_cuda_execution_error(exc):
                raise
            continue
    return None


@lru_cache(maxsize=1)
def _torchvision_function() -> Optional[Callable]:
    try:
        from torchvision.ops import deform_conv2d
        from torchvision.extension import _has_ops
        return deform_conv2d if _has_ops() else None
    except (ImportError, OSError, AttributeError):
        return None
    except RuntimeError as exc:
        if _is_cuda_execution_error(exc):
            raise
        return None


def _regular_grid(kernel_size: int, dilation: int, reference: Tensor) -> Tensor:
    """Kx2 x-major regular grid, identical to InternImage's dilation grid."""
    axis = (torch.arange(kernel_size, device=reference.device, dtype=reference.dtype)
            - kernel_size // 2) * dilation
    gx, gy = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((gx, gy), dim=-1).reshape(kernel_size * kernel_size, 2)


def dcnv3_core_pytorch(
    x: Tensor, offsets: Tensor, masks: Tensor, kernel_size: int,
    stride: int = 1, dilation: int = 1, groups: int = 4, offset_scale: float = 1.0,
) -> Tensor:
    """Exact group-shared bilinear DCNv3 sampling using grid_sample.

    x: NCHW; offsets: B,G,K,2,Hout,Wout with (x,y) coordinate order;
    masks: B,G,K,Hout,Wout, already softmax-normalized along K.
    The same-padding reference center is (x_out*stride, y_out*stride).
    """
    batch, channels, height, width = x.shape
    out_h, out_w = offsets.shape[-2:]
    channels_per_group = channels // groups
    yy, xx = torch.meshgrid(
        torch.arange(out_h, device=x.device, dtype=x.dtype) * stride,
        torch.arange(out_w, device=x.device, dtype=x.dtype) * stride,
        indexing="ij",
    )
    center = torch.stack((xx, yy), dim=-1).reshape(1, 1, out_h, out_w, 1, 2)
    regular = _regular_grid(kernel_size, dilation, x).reshape(1, 1, 1, 1, -1, 2)
    delta = offsets.permute(0, 1, 4, 5, 2, 3)
    samples = center + offset_scale * (regular + delta)
    # align_corners=False: pixel i is at normalized (2*(i+0.5)/size - 1).
    grid_x = (samples[..., 0] + 0.5) * (2.0 / width) - 1.0
    grid_y = (samples[..., 1] + 0.5) * (2.0 / height) - 1.0
    grid = torch.stack((grid_x, grid_y), -1).reshape(batch * groups, out_h * out_w, -1, 2)
    grouped = x.reshape(batch * groups, channels_per_group, height, width)
    sampled = F.grid_sample(grouped, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    weights = masks.permute(0, 1, 3, 4, 2).reshape(batch * groups, 1, out_h * out_w, -1)
    return (sampled * weights).sum(-1).reshape(batch, channels, out_h, out_w)


def dcnv3_core_torchvision(
    x: Tensor, offsets: Tensor, masks: Tensor, kernel_size: int,
    stride: int = 1, dilation: int = 1, groups: int = 4, offset_scale: float = 1.0,
) -> Tensor:
    """Equivalent DCNv3 expressed by deform_conv2d with tied sampling weights.

    torchvision's order is y-major and (y,x), whereas InternImage's is x-major
    and (x,y). The explicit permutation and regular-grid correction also make
    this backend equivalent when offset_scale differs from one.
    """
    operator = _torchvision_function()
    if operator is None:
        raise _BackendUnavailableError("torchvision deform_conv2d is unavailable; select backend='pytorch'")
    batch, channels = x.shape[:2]
    out_h, out_w = offsets.shape[-2:]
    regular = _regular_grid(kernel_size, dilation, x).reshape(1, 1, -1, 2, 1, 1)
    corrected = offset_scale * offsets + (offset_scale - 1.0) * regular
    # B,G,Kx,Ky,XY,H,W -> B,G,Ky,Kx,YX,H,W -> torchvision offset channels.
    corrected = corrected.reshape(batch, groups, kernel_size, kernel_size, 2, out_h, out_w)
    corrected = corrected.transpose(2, 3)[:, :, :, :, [1, 0], :, :]
    tv_offsets = corrected.contiguous().reshape(batch, groups * kernel_size * kernel_size * 2, out_h, out_w)
    tv_masks = masks.reshape(batch, groups, kernel_size, kernel_size, out_h, out_w)
    tv_masks = tv_masks.transpose(2, 3).contiguous().reshape(batch, groups * kernel_size * kernel_size, out_h, out_w)
    # Depthwise weight grouping is independent of the G offset/mask groups.
    weight = torch.ones(channels, 1, kernel_size, kernel_size, device=x.device, dtype=x.dtype)
    return operator(x, tv_offsets, weight, stride=(stride, stride),
                    padding=(dilation * (kernel_size // 2),) * 2,
                    dilation=(dilation, dilation), mask=tv_masks)


class ChannelLayerNorm(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=1e-6)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class DCNv3(nn.Module):
    """Trainable NCHW DCNv3 with no mandatory compiled extension.

    ``auto`` prefers an installed official CUDA operator on CUDA, then a working
    torchvision operator, then PyTorch grid_sample. Explicit backends fail with
    an informative error instead of silently changing the requested behavior.
    ``conv`` is an export approximation, never an equivalent fusion.
    """

    def __init__(
        self, channels: int, kernel_size: int = 3, stride: int = 1,
        dilation: int = 1, groups: int = 4, offset_scale: float = 1.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if min(channels, groups, kernel_size, stride, dilation) < 1 or channels % groups:
            raise ValueError("DCNv3 requires positive parameters and channels divisible by groups")
        if kernel_size % 2 == 0:
            raise ValueError("DCNv3 supports odd kernel sizes with same padding")
        if backend not in BACKENDS or offset_scale <= 0:
            raise ValueError(f"Expected backend in {sorted(BACKENDS)} and offset_scale > 0")
        self.channels, self.groups = channels, groups
        self.kernel_size, self.stride, self.dilation = kernel_size, stride, dilation
        self.pad = dilation * (kernel_size // 2)
        self.offset_scale, self.backend = float(offset_scale), backend
        self.export_mode: Optional[str] = None
        self._failed_backends: set[str] = set()
        self._logged_backend: Optional[str] = None
        self.debug_checks = False
        points = kernel_size * kernel_size
        self.input_proj = nn.Conv2d(channels, channels, 1)
        self.dw_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size, stride, self.pad,
                      dilation=dilation, groups=channels),
            ChannelLayerNorm(channels), nn.GELU(),
        )
        self.offset = nn.Conv2d(channels, groups * points * 2, 1)
        self.mask = nn.Conv2d(channels, groups * points, 1)
        self.output_proj = nn.Conv2d(channels, channels, 1)
        for layer in (self.offset, self.mask):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        for layer in (self.input_proj, self.output_proj):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("static_weight", torch.full((channels, 1, kernel_size, kernel_size), 1.0 / points), persistent=False)

    def set_export_mode(self, mode: Optional[str]) -> "DCNv3":
        if mode is not None and mode not in BACKENDS:
            raise ValueError(f"Unsupported DCNv3 export mode: {mode}")
        self.export_mode = mode
        if mode == "conv":
            LOGGER.warning("DCNv3 conv export discards learned offsets/masks; re-evaluate or fine-tune the exported model")
        return self

    def set_debug_checks(self, enabled: bool = True) -> "DCNv3":
        """Enable strict numerical diagnostics; CUDA checks synchronize the device.

        This changes no parameters or sampling values. Environment variable
        DG_DCNV3_DEBUG=1 also enables it, including on previously saved modules.
        Keep it disabled for ordinary training throughput.
        """
        self.debug_checks = bool(enabled)
        return self

    def _debug_enabled(self) -> bool:
        return getattr(self, "debug_checks", False) or os.environ.get("DG_DCNV3_DEBUG", "").lower() in {
            "1", "true", "yes", "on",
        }

    def _check_sampling_numbers(self, x: Tensor, offsets: Tensor, masks: Tensor, backend: str) -> None:
        """Fail before native sampling on invalid data; never repair or clip it."""
        context = (f"DCNv3 backend={backend}, channels={self.channels}, groups={self.groups}, "
                   f"input_shape={tuple(x.shape)}, device={x.device}")
        for name, tensor in (("projected_features", x), ("offsets", offsets), ("masks", masks)):
            if not bool(torch.isfinite(tensor.detach()).all().item()):
                raise FloatingPointError(f"{context}: non-finite {name}; sampler was not launched")
        # torchvision's backward kernels cast coordinates to integer indices.
        # Coordinates far outside the image are mathematically zero samples, but
        # magnitudes beyond integer range are unsafe to pass to native kernels.
        maximum_offset = float(offsets.detach().abs().amax().item())
        regular_radius = self.dilation * (self.kernel_size // 2)
        reference_extent = self.stride * (max(offsets.shape[-2:]) - 1)
        coordinate_bound = reference_extent + self.offset_scale * (regular_radius + maximum_offset)
        if coordinate_bound >= 2**30:
            raise FloatingPointError(f"{context}: sampling-coordinate bound {coordinate_bound:.3g} "
                                     "exceeds the debug native-index safety range; sampler was not launched")

    def to_static_conv(self) -> nn.Sequential:
        """Return zero-offset/uniform-mask approximation with copied projections.

        With offset_scale=1 this matches the *initial* sampler exactly, while
        trained offsets/masks are discarded. For other scales even the initial
        regular sampling grid is approximated by the unscaled static kernel.
        """
        LOGGER.warning("Replacing DCNv3 by static convolution is approximate and requires fresh validation")
        conv = nn.Conv2d(self.channels, self.channels, self.kernel_size, self.stride,
                         self.pad, dilation=self.dilation, groups=self.channels, bias=False)
        conv = conv.to(device=self.input_proj.weight.device, dtype=self.input_proj.weight.dtype)
        with torch.no_grad():
            conv.weight.copy_(self.static_weight)
        return nn.Sequential(copy.deepcopy(self.input_proj), conv, copy.deepcopy(self.output_proj))

    def _official_core(self, x: Tensor, offsets: Tensor, masks: Tensor) -> Tensor:
        function = _official_function()
        if function is None or not x.is_cuda:
            raise _BackendUnavailableError("Official DCNv3 needs an installed InternImage CUDA extension and a CUDA input")
        batch = x.shape[0]
        out_h, out_w = offsets.shape[-2:]
        nhwc = x.permute(0, 2, 3, 1).contiguous()
        flat_offset = offsets.permute(0, 4, 5, 1, 2, 3).reshape(batch, out_h, out_w, -1).contiguous()
        flat_mask = masks.permute(0, 3, 4, 1, 2).reshape(batch, out_h, out_w, -1).contiguous()
        arguments = (
            nhwc, flat_offset, flat_mask, self.kernel_size, self.kernel_size,
            self.stride, self.stride, self.pad, self.pad, self.dilation, self.dilation,
            self.groups, self.channels // self.groups, self.offset_scale, 256,
        )
        # Older official wrappers predate remove_center; do not impose a newer
        # wrapper ABI on an already installed working CUDA extension.
        signature = inspect.signature(function.forward)
        if "remove_center" in signature.parameters:
            arguments += (0,)
        output = function.apply(*arguments)
        return output.permute(0, 3, 1, 2).contiguous()

    def _sample(self, x: Tensor, offsets: Tensor, masks: Tensor) -> Tensor:
        mode = self.export_mode or self.backend
        if self._debug_enabled():
            self._check_sampling_numbers(x, offsets, masks, mode)
        candidates = [mode] if mode != "auto" else (
            (["official"] if x.is_cuda else []) + ["torchvision", "pytorch"])
        for backend in candidates:
            if backend in self._failed_backends and mode == "auto":
                continue
            try:
                if backend == "official":
                    result = self._official_core(x, offsets, masks)
                elif backend == "torchvision":
                    result = dcnv3_core_torchvision(x, offsets, masks, self.kernel_size,
                                                self.stride, self.dilation, self.groups, self.offset_scale)
                elif backend == "pytorch":
                    result = dcnv3_core_pytorch(x, offsets, masks, self.kernel_size,
                                              self.stride, self.dilation, self.groups, self.offset_scale)
                else:
                    raise RuntimeError(f"Unexpected sampling backend {backend}")
                if self._logged_backend != backend:
                    LOGGER.info("DCNv3 backend: %s (channels=%d, groups=%d)", backend, self.channels, self.groups)
                    self._logged_backend = backend
                return result
            except (RuntimeError, NotImplementedError, OSError, TypeError) as exc:
                if mode == "auto" and backend != "pytorch" and _backend_is_unavailable(exc):
                    self._failed_backends.add(backend)
                    LOGGER.warning("DCNv3 %s unavailable, trying fallback: %s", backend, exc)
                    continue
                LOGGER.error("DCNv3 %s failed (channels=%d, groups=%d, input=%s); "
                             "preserving the original error and stopping without backend fallback",
                             backend, self.channels, self.groups, tuple(x.shape))
                raise
        raise RuntimeError("No usable DCNv3 backend")

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f"DCNv3 expects BCHW with C={self.channels}, got {tuple(x.shape)}")
        projected = self.input_proj(x)
        if (self.export_mode or self.backend) == "conv":
            static = F.conv2d(projected, self.static_weight.to(dtype=projected.dtype),
                              stride=self.stride, padding=self.pad, dilation=self.dilation, groups=self.channels)
            return self.output_proj(static)
        features = self.dw_conv(x)
        batch, _, out_h, out_w = features.shape
        points = self.kernel_size * self.kernel_size
        raw_offsets = self.offset(features).reshape(batch, self.groups, points, 2, out_h, out_w)
        raw_masks = self.mask(features).reshape(batch, self.groups, points, out_h, out_w)
        output_dtype = projected.dtype
        # Sampling and softmax stay FP32 under AMP. Projections retain mixed precision.
        compute_dtype = torch.float64 if projected.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=x.device.type, enabled=False):
            masks = raw_masks.to(compute_dtype).softmax(dim=2)
            sampled = self._sample(projected.to(compute_dtype), raw_offsets.to(compute_dtype), masks)
        return self.output_proj(sampled.to(output_dtype))


class DCNv3_C3k2(C3k2):
    """Keep upstream C3k2 weights and refine its output with a DCNv3 residual.

    The small learned residual scale permits useful pretrained transfer without
    discarding the original cv1, cv2 and m children or blocking DCN gradients.
    """

    def __init__(
        self, c1: int, c2: int, n: int = 1, c3k: bool = False,
        e: float = 0.5, g: int = 1, shortcut: bool = True,
        groups: int = 4, backend: str = "auto",
    ) -> None:
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        if c2 % groups:
            raise ValueError(f"DCNv3_C3k2 c2={c2} must be divisible by groups={groups}")
        self.dcn = DCNv3(c2, groups=groups, backend=backend)
        self.residual_scale = nn.Parameter(torch.tensor(0.01))

    def forward(self, x: Tensor) -> Tensor:
        features = super().forward(x)
        return features + self.residual_scale * self.dcn(features)

    def forward_split(self, x: Tensor) -> Tensor:
        """Exporter substitutes C2f.forward_split, so preserve the DCN residual."""
        features = super().forward_split(x)
        return features + self.residual_scale * self.dcn(features)
````

## models/dyhead.py

````python
"""Scale, space and task attention preceding the unchanged YOLO DFL decoder."""
from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.head import Detect

from .dcnv3 import DCNv3


class DynamicReLU(nn.Module):
    """Input-conditioned channel activation max(a1*x+b1, a2*x+b2)."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.coefficients = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, hidden, 1),
            nn.ReLU(), nn.Conv2d(hidden, channels * 4, 1),
        )
        nn.init.zeros_(self.coefficients[-1].weight)
        nn.init.zeros_(self.coefficients[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        a1, a2, b1, b2 = self.coefficients(x).tanh().chunk(4, dim=1)
        return torch.maximum((1.0 + a1) * x + b1, a2 * x + b2)


class DyHeadBlock(nn.Module):
    """Learned adjacent-scale fusion -> deformable space -> channel/task attention.

    Input and output are lists of BCHW tensors with equal channel counts. Spatial
    dimensions and number of levels are preserved. P2 through P5 are supported
    without any special-case feature resizing rules.
    """

    def __init__(self, channels: int, groups: int = 4, backend: str = "auto") -> None:
        super().__init__()
        if channels <= 0 or groups <= 0 or channels % groups:
            raise ValueError("DyHead channels must be positive and divisible by groups")
        self.channels = channels
        hidden = max(channels // 4, 8)
        # Pairwise source/target descriptors learn cross-scale correlations.
        self.scale_attention = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, 1), nn.ReLU(), nn.Conv2d(hidden, 1, 1),
        )
        self.level_bias = nn.Parameter(torch.zeros(3))
        self.spatial_align = DCNv3(channels, groups=groups, backend=backend)
        self.spatial_norm = nn.GroupNorm(1, channels)
        self.spatial_attention = nn.Conv2d(channels, 1, 3, padding=1)
        self.task_attention = DynamicReLU(channels)

    def forward(self, features: Sequence[Tensor]) -> list[Tensor]:
        if not features:
            raise ValueError("DyHeadBlock requires a nonempty list of feature levels")
        if any(x.ndim != 4 or x.shape[1] != self.channels for x in features):
            raise ValueError(f"All DyHead levels must be BCHW with {self.channels} channels")
        pooled = [F.adaptive_avg_pool2d(x, 1) for x in features]
        outputs: list[Tensor] = []
        for level, target in enumerate(features):
            start, end = max(level - 1, 0), min(level + 2, len(features))
            neighbors, logits = [], []
            for source_level in range(start, end):
                source = features[source_level]
                if source_level != level:
                    source = F.interpolate(source, size=target.shape[-2:], mode="bilinear", align_corners=False)
                neighbors.append(source)
                pair = torch.cat((pooled[source_level], pooled[level]), dim=1)
                logits.append(self.scale_attention(pair) + self.level_bias[source_level - level + 1])
            weights = torch.stack(logits, dim=1).softmax(dim=1)
            fused = (torch.stack(neighbors, dim=1) * weights).sum(dim=1)
            aligned = self.spatial_norm(self.spatial_align(fused))
            spatial = aligned * (2.0 * self.spatial_attention(aligned).sigmoid())
            outputs.append(self.task_attention(spatial))
        return outputs


class _TaskGate(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(channels // 4, 8)
        self.layers = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, hidden, 1),
            nn.SiLU(), nn.Conv2d(hidden, channels, 1),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        return x * (2.0 * self.layers(x).sigmoid())


class DyDetect(Detect):
    """DyHead refinement plus independent class/box gates on an upstream Detect.

    ``cv2``, ``cv3``, ``reg_max=16``, anchor-free decoding and DFL remain upstream
    modules. The original per-scale channels are preserved for weight transfer.
    YOLO's detection loss and TaskAlignedAssigner consume the same raw outputs.
    This implementation targets ordinary YOLO11 Detect, not end-to-end YOLOv10.
    """

    def __init__(
        self, nc: int = 80, ch: tuple[int, ...] = (), hidden: int = 64,
        blocks: int = 1, groups: int = 4, backend: str = "auto",
    ) -> None:
        if not ch or blocks < 1 or hidden < 1 or groups < 1 or hidden % groups:
            raise ValueError("DyDetect requires feature channels, >=1 blocks, and hidden divisible by groups")
        super().__init__(nc=nc, ch=ch)
        self.adapters = nn.ModuleList(Conv(c, hidden, 1) for c in ch)
        self.dyhead = nn.ModuleList(DyHeadBlock(hidden, groups, backend) for _ in range(blocks))
        self.restore = nn.ModuleList(nn.Conv2d(hidden, c, 1) for c in ch)
        self.refine_scale = nn.Parameter(torch.full((len(ch),), 0.01))
        self.regression_gates = nn.ModuleList(_TaskGate(c) for c in ch)
        self.classification_gates = nn.ModuleList(_TaskGate(c) for c in ch)

    def forward(self, x: list[Tensor]) -> list[Tensor] | tuple | Tensor:
        if self.end2end:
            raise RuntimeError("DyDetect targets YOLO11's anchor-free Detect; end2end mode is unsupported")
        if len(x) != self.nl:
            raise ValueError(f"DyDetect expects {self.nl} scales, received {len(x)}")
        common = [adapter(feature) for adapter, feature in zip(self.adapters, x)]
        for block in self.dyhead:
            common = block(common)
        refined = [feature + self.refine_scale[i] * self.restore[i](common[i]) for i, feature in enumerate(x)]
        raw = [torch.cat((self.cv2[i](self.regression_gates[i](feature)),
                          self.cv3[i](self.classification_gates[i](feature))), dim=1)
               for i, feature in enumerate(refined)]
        if self.training:
            return raw
        decoded = self._inference(raw)
        return decoded if self.export else (decoded, raw)
````

## models/repconv.py

````python
"""Train-time RepVGG branches with exact BatchNorm folding for inference."""
from __future__ import annotations

import logging
from typing import Optional, Union

import torch
from torch import Tensor, nn
import torch.nn.functional as F

LOGGER = logging.getLogger(__name__)


class _ConvBN(nn.Module):
    """Named children allow pretrained Conv/BN weights to be copied explicitly."""

    def __init__(self, c1: int, c2: int, k: int, s: int, p: int, g: int, d: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, p, dilation=d, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)

    def forward(self, x: Tensor) -> Tensor:
        return self.bn(self.conv(x))


class RepConv(nn.Module):
    """3x3+1x1+optional identity branches, fused exactly using BN running statistics.

    The identity branch exists only when shape and stride permit it. ``d`` denotes
    dilation; the 1x1 branch becomes the center tap of the fused dilated kernel.
    ``switch_to_deploy`` requires eval mode, because batch statistics cannot be
    represented by a fixed inference convolution.
    """

    default_act = nn.SiLU()

    def __init__(
        self, c1: int, c2: int, k: int = 3, s: int = 1,
        p: Optional[int] = None, g: int = 1, d: int = 1,
        act: Union[bool, nn.Module] = True, deploy: bool = False,
    ) -> None:
        super().__init__()
        if k != 3 or min(c1, c2, s, g, d) < 1 or c1 % g or c2 % g:
            raise ValueError("RepConv requires k=3, positive dimensions, and channels divisible by groups")
        p = d if p is None else p
        if p != d:
            raise ValueError("RepConv supports same-padding only (p must equal dilation)")
        self.c1, self.c2, self.k, self.s, self.p, self.g, self.d = c1, c2, k, s, p, g, d
        self.deploy = deploy
        self.act = nn.SiLU() if act is True else act if isinstance(act, nn.Module) else nn.Identity()
        if deploy:
            self.conv = nn.Conv2d(c1, c2, 3, s, p, dilation=d, groups=g, bias=True)
        else:
            self.conv1 = _ConvBN(c1, c2, 3, s, p, g, d)
            self.conv2 = _ConvBN(c1, c2, 1, s, 0, g)
            self.bn: Optional[nn.BatchNorm2d] = nn.BatchNorm2d(c1) if c1 == c2 and s == 1 else None

    def forward(self, x: Tensor) -> Tensor:
        if self.deploy:
            return self.forward_fuse(x)
        identity = self.bn(x) if self.bn is not None else 0
        return self.act(self.conv1(x) + self.conv2(x) + identity)

    def forward_fuse(self, x: Tensor) -> Tensor:
        return self.act(self.conv(x))

    def _fuse_branch(self, branch: Optional[nn.Module]) -> tuple[Tensor, Tensor]:
        ref = self.conv1.conv.weight
        if branch is None:
            return torch.zeros_like(ref), torch.zeros(self.c2, device=ref.device, dtype=ref.dtype)
        if isinstance(branch, _ConvBN):
            kernel, bn = branch.conv.weight, branch.bn
        elif isinstance(branch, nn.BatchNorm2d):
            kernel = torch.zeros_like(ref)
            channels_per_group = self.c1 // self.g
            index = torch.arange(self.c2, device=ref.device)
            kernel[index, index % channels_per_group, 1, 1] = 1
            bn = branch
        else:
            raise TypeError(f"Unexpected fusion branch {type(branch).__name__}")
        scale = bn.weight / (bn.running_var + bn.eps).sqrt()
        return kernel * scale.reshape(-1, 1, 1, 1), bn.bias - bn.running_mean * scale

    def get_equivalent_kernel_bias(self) -> tuple[Tensor, Tensor]:
        if self.deploy:
            return self.conv.weight, self.conv.bias
        k3, b3 = self._fuse_branch(self.conv1)
        k1, b1 = self._fuse_branch(self.conv2)
        ki, bi = self._fuse_branch(self.bn)
        return k3 + F.pad(k1, (1, 1, 1, 1)) + ki, b3 + b1 + bi

    @torch.no_grad()
    def switch_to_deploy(self) -> "RepConv":
        if self.deploy:
            return self
        if self.training:
            raise RuntimeError("Call RepConv.eval() before fusing its BatchNorm branches")
        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv = nn.Conv2d(
            self.c1, self.c2, 3, self.s, self.p, dilation=self.d, groups=self.g, bias=True,
        ).to(device=kernel.device, dtype=kernel.dtype)
        self.conv.weight.copy_(kernel)
        self.conv.bias.copy_(bias)
        del self.conv1, self.conv2, self.bn
        self.deploy = True
        LOGGER.debug("Fused RepConv(%d -> %d, stride=%d)", self.c1, self.c2, self.s)
        return self

    def fuse_conv(self) -> "RepConv":
        return self.switch_to_deploy()

    def fuse_convs(self) -> "RepConv":
        return self.switch_to_deploy()

    def fuse(self) -> "RepConv":
        return self.switch_to_deploy()
````

## models/yolo11n_dg.py

````python
"""Version-checked Ultralytics extension, architecture switches and COCO transfer.

The installed package is never edited. We extend its parser AST in an isolated
namespace, preserving all upstream channel/depth scaling and special cases.
"""
from __future__ import annotations

import ast
import inspect
import logging
import math
import os
import re
import tempfile
import textwrap
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from torch import nn

from utils.common import ROOT, load_yaml, resolve_path
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn import tasks
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import torch_utils

from .repconv import RepConv
from .dcnv3 import DCNv3, DCNv3_C3k2
from .dyhead import DyDetect, DyHeadBlock

LOGGER = logging.getLogger(__name__)
TESTED_VERSION = "8.3.231"
ABLATIONS = {
    "baseline": dict(repconv=False, dcnv3=False, dyhead=False, p2=False),
    "repconv": dict(repconv=True, dcnv3=False, dyhead=False, p2=False),
    "dcnv3": dict(repconv=False, dcnv3=True, dyhead=False, p2=False),
    "dyhead": dict(repconv=False, dcnv3=False, dyhead=True, p2=False),
    "p2": dict(repconv=False, dcnv3=False, dyhead=False, p2=True),
    "full": dict(repconv=True, dcnv3=True, dyhead=True, p2=True),
}
_REGISTERED = False


class _ParserExtension(ast.NodeTransformer):
    """Add custom modules without copying or simplifying the upstream parser."""
    def __init__(self) -> None:
        self.found: set[str] = set()

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        self.generic_visit(node)
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in {"base_modules", "repeat_modules"}:
                added = ["RepConv", "DCNv3_C3k2"] if target.id == "base_modules" else ["DCNv3_C3k2"]
                node.value = ast.BinOp(node.value, ast.BitOr(), ast.Set([ast.Name(n, ast.Load()) for n in added]))
                self.found.add(target.id)
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if (isinstance(node.left, ast.Name) and node.left.id == "m" and len(node.ops) == 1
                and isinstance(node.ops[0], ast.Is) and isinstance(node.comparators[0], ast.Name)
                and node.comparators[0].id == "C3k2"):
            node.ops = [ast.In()]
            node.comparators = [ast.Tuple([ast.Name("C3k2", ast.Load()), ast.Name("DCNv3_C3k2", ast.Load())], ast.Load())]
            self.found.add("c3k2")
        return node

    def visit_If(self, node: ast.If) -> ast.AST:
        self.generic_visit(node)
        if (isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name)
                and node.test.left.id == "m" and len(node.test.comparators) == 1
                and isinstance(node.test.comparators[0], ast.Name) and node.test.comparators[0].id == "AIFI"):
            custom = ast.parse('''
if m is DyDetect:
    args = [args[0], [ch[x] for x in f], *args[1:]]
    m.legacy = legacy
    c2 = ch[f[-1]]
elif m is DCNv3:
    c2 = ch[f]
    args = [c2, *args]
''').body[0]
            custom.orelse[0].orelse = [node]
            self.found.add("heads")
            return custom
        return node


def register_modules() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    if ultralytics.__version__ != TESTED_VERSION:
        raise RuntimeError(f"This parser extension is verified for ultralytics=={TESTED_VERSION}; "
                           f"found {ultralytics.__version__}. Run setup_conda.ps1 to install the pinned release; "
                           "torch/torchvision/CUDA are preserved.")
    original = tasks.parse_model
    tree = ast.parse(inspect.getsource(original))
    extension = _ParserExtension()
    tree = extension.visit(tree)
    expected = {"base_modules", "repeat_modules", "c3k2", "heads"}
    if extension.found != expected:
        raise RuntimeError(f"Ultralytics parser changed: expected {expected}, found {extension.found}")
    ast.fix_missing_locations(tree)
    namespace = dict(original.__globals__)
    namespace.update(RepConv=RepConv, DCNv3=DCNv3, DCNv3_C3k2=DCNv3_C3k2,
                     DyDetect=DyDetect, DyHeadBlock=DyHeadBlock)
    exec(compile(tree, "<dg_yolo_parse_model>", "exec"), namespace)
    tasks.parse_model = namespace["parse_model"]
    # Expose new names for tooling; leave upstream RepConv identity untouched.
    for name in ("DCNv3", "DCNv3_C3k2", "DyDetect", "DyHeadBlock"):
        setattr(tasks, name, namespace[name])
    # Upstream THOP probing uses torch.empty. Uninitialized values can overflow
    # learned offsets and crash a native deformable sampler before training.
    # Keep the upstream profiling algorithm but initialize its probe tensors.
    original_flops = torch_utils.get_flops
    profile_source = inspect.getsource(original_flops)
    if "torch.empty(" not in profile_source:
        raise RuntimeError("Ultralytics profiling API changed; audit the initialized-input patch.")
    profile_namespace = dict(original_flops.__globals__)
    exec(compile(profile_source.replace("torch.empty(", "torch.zeros("),
                 "<dg_initialized_flops_probe>", "exec"), profile_namespace)
    initialized_flops = profile_namespace["get_flops"]

    def dispatch_flops(model: nn.Module, imgsz: Any = 640) -> float:
        if any(isinstance(module, DCNv3) for module in model.modules()):
            return initialized_flops(model, imgsz)
        return original_flops(model, imgsz)

    torch_utils.get_flops = dispatch_flops
    # Final validation and prediction warm up AutoBackend with torch.empty too.
    # Only replace the artificial allocation for models containing our DCNv3;
    # the upstream loop, dtype/device selection and NMS warmup stay intact.
    original_warmup = AutoBackend.warmup
    warmup_tree = ast.parse(textwrap.dedent(inspect.getsource(original_warmup)))

    class _InitializeWarmupProbe(ast.NodeTransformer):
        replacements = 0

        def visit_Call(self, node: ast.Call) -> ast.AST:
            self.generic_visit(node)
            if (isinstance(node.func, ast.Attribute) and node.func.attr == "empty"
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch"):
                node.func.attr = "zeros"
                self.replacements += 1
            return node

    initialize_probe = _InitializeWarmupProbe()
    warmup_tree = initialize_probe.visit(warmup_tree)
    if initialize_probe.replacements != 1:
        raise RuntimeError("Ultralytics AutoBackend warmup changed; audit the initialized-input patch.")
    ast.fix_missing_locations(warmup_tree)
    warmup_namespace = dict(original_warmup.__globals__)
    exec(compile(warmup_tree, "<dg_initialized_backend_warmup>", "exec"), warmup_namespace)
    initialized_warmup = warmup_namespace["warmup"]

    def dispatch_warmup(self: AutoBackend, imgsz: tuple[int, int, int, int] = (1, 3, 640, 640)) -> None:
        model = getattr(self, "model", None)
        contains_dcn = isinstance(model, nn.Module) and any(
            isinstance(module, DCNv3) or getattr(module, "original_name", None) == "DCNv3"
            for module in model.modules()
        )
        if contains_dcn:
            return initialized_warmup(self, imgsz)
        return original_warmup(self, imgsz)

    AutoBackend.warmup = dispatch_warmup
    _REGISTERED = True


def expand_config(config: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    """Construct full P2 PAN-FPN or the original three-level YOLO11n neck."""
    d = deepcopy(config)
    if "dg" not in d:
        return d
    flags = dict(d["dg"])
    flags.update({k: v for k, v in overrides.items() if v is not None})
    flags.setdefault("backend", "auto")
    d["dg"] = flags
    backbone = [
        [-1, 1, "Conv", [64, 3, 2]], [-1, 1, "Conv", [128, 3, 2]],
        [-1, 2, "C3k2", [256, False, .25]], [-1, 1, "Conv", [256, 3, 2]],
        [-1, 2, "C3k2", [512, False, .25]], [-1, 1, "Conv", [512, 3, 2]],
        [-1, 2, "C3k2", [512, True]], [-1, 1, "Conv", [1024, 3, 2]],
        [-1, 2, "C3k2", [1024, True]], [-1, 1, "SPPF", [1024, 5]],
        [-1, 2, "C2PSA", [1024]],
    ]
    head = [
        [-1, 1, "nn.Upsample", [None, 2, "nearest"]], [[-1, 6], 1, "Concat", [1]],
        [-1, 2, "C3k2", [512, False]],
        [-1, 1, "nn.Upsample", [None, 2, "nearest"]], [[-1, 4], 1, "Concat", [1]],
        [-1, 2, "C3k2", [256, False]],
    ]
    if flags.get("p2", True):
        head += [
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]], [[-1, 2], 1, "Concat", [1]],
            [-1, 2, "C3k2", [128, False]],  # 19: P2 /4
            [-1, 1, "Conv", [128, 3, 2]], [[-1, 16], 1, "Concat", [1]],
            [-1, 2, "C3k2", [256, False]],  # 22: P3 /8
            [-1, 1, "Conv", [256, 3, 2]], [[-1, 13], 1, "Concat", [1]],
            [-1, 2, "C3k2", [512, False]],  # 25: P4 /16
            [-1, 1, "Conv", [512, 3, 2]], [[-1, 10], 1, "Concat", [1]],
            [-1, 2, "C3k2", [1024, True]],  # 28: P5 /32
        ]
        sources = [19, 22, 25, 28]
    else:
        head += [
            [-1, 1, "Conv", [256, 3, 2]], [[-1, 13], 1, "Concat", [1]],
            [-1, 2, "C3k2", [512, False]],
            [-1, 1, "Conv", [512, 3, 2]], [[-1, 10], 1, "Concat", [1]],
            [-1, 2, "C3k2", [1024, True]],
        ]
        sources = [16, 19, 22]
    if flags.get("repconv", True):
        for idx in (3, 5, 7):
            backbone[idx][2] = "RepConv"
        for layer in head:
            if layer[2] == "Conv" and layer[3][1] == 3:
                layer[2] = "RepConv"
    if flags.get("dcnv3", True):
        for idx in (4, 6, 8):
            backbone[idx][2] = "DCNv3_C3k2"
            # Pad the conventional C3k2 arguments, then custom groups/backend.
            base = backbone[idx][3]
            base.extend([.5] if len(base) == 2 else [])
            base.extend([1, True, int(flags.get("groups", 4)), flags["backend"]])
    if flags.get("dyhead", True):
        head.append([sources, 1, "DyDetect", [d["nc"], int(flags.get("hidden", 64)),
                                              int(flags.get("blocks", 1)), int(flags.get("groups", 4)), flags["backend"]]])
    else:
        head.append([sources, 1, "Detect", [d["nc"]]])
    d.update(backbone=backbone, head=head, scale="n")
    return d


def fuse_repconv(model: nn.Module) -> int:
    count = 0
    model.eval()
    for module in list(model.modules()):
        if isinstance(module, RepConv) and not getattr(module, "deploy", False):
            module.switch_to_deploy()
            count += 1
    return count


def transfer_pretrained(target: nn.Module, source: nn.Module) -> dict[str, int]:
    """Map backbone, PAN levels and P3-P5 regression branches by meaning/shape."""
    src = source.float().state_dict()
    dst = target.state_dict()
    p2 = bool(getattr(target, "yaml", {}).get("dg", {}).get("p2", False))
    source_p2 = bool(getattr(source, "yaml", {}).get("dg", {}).get("p2", False))
    index_map = {i: i for i in range(17)}
    if p2 and not source_p2:
        index_map.update({17: 23, 18: 24, 19: 25, 20: 26, 21: 27, 22: 28, 23: 29})
    elif source_p2 and not p2:
        index_map.update({23: 17, 24: 18, 25: 19, 26: 20, 27: 21, 28: 22, 29: 23})
    else:
        index_map.update({i: i for i in range(17, len(source.model))})
    chosen: dict[str, torch.Tensor] = {}
    touched_rep: set[str] = set()
    for key, tensor in src.items():
        mapped = key
        match = re.match(r"model\.(\d+)\.(.+)", key)
        if not match or int(match[1]) not in index_map:
            continue
        old = int(match[1])
        rest = match[2]
        shift = int(p2) - int(source_p2)
        if old == len(source.model) - 1 and shift:
            scale_key = re.match(r"(cv[23]|adapters|restore|regression_gates|classification_gates)\.(\d+)\.(.*)", rest)
            if scale_key:
                new_scale = int(scale_key[2]) + shift
                if new_scale < 0:
                    continue
                rest = f"{scale_key[1]}.{new_scale}.{scale_key[3]}"
        prefix = f"model.{index_map[old]}."
        module = target.model[index_map[old]]
        original_module = source.model[old]
        if isinstance(module, RepConv) and not isinstance(original_module, RepConv):
            rest = "conv1." + rest
            touched_rep.add(prefix[:-1])
        elif isinstance(original_module, RepConv) and not isinstance(module, RepConv):
            # Transfer the main branch as an initialization; this is not deploy fusion.
            if not rest.startswith("conv1."):
                continue
            rest = rest[len("conv1."):]
        mapped = prefix + rest
        if mapped in dst and dst[mapped].shape == tensor.shape:
            chosen[mapped] = tensor
    target.load_state_dict(chosen, strict=False)
    # Neutral secondary branches preserve the transferred Conv+BN output.
    for name, module in target.named_modules():
        if name in touched_rep:
            with torch.no_grad():
                module.conv2.bn.weight.zero_()
                module.conv2.bn.bias.zero_()
                if module.bn is not None:
                    module.bn.weight.zero_()
                    module.bn.bias.zero_()
    report = {"matched_tensors": len(chosen), "target_tensors": len(dst),
              "matched_parameters_and_buffers": sum(v.numel() for v in chosen.values()),
              "target_parameters_and_buffers": sum(v.numel() for v in dst.values())}
    LOGGER.info("Pretrained transfer: %s; incompatible/new layers remain initialized", report)
    target.transfer_report = report
    return report


class DgDetectionModel(DetectionModel):
    def __init__(self, cfg: str | dict = "configs/yolo11n-dg.yaml", ch: int = 3,
                 nc: int | None = None, verbose: bool = True) -> None:
        register_modules()
        d = load_yaml(cfg) if not isinstance(cfg, dict) else deepcopy(cfg)
        if nc is not None:
            d["nc"] = nc
        super().__init__(expand_config(d), ch=ch, nc=nc, verbose=verbose)

    def load(self, weights: Any, verbose: bool = True) -> None:
        source = weights["model"] if isinstance(weights, dict) else weights
        transfer_pretrained(self, source)

    def fuse(self, verbose: bool = True) -> DgDetectionModel:
        fuse_repconv(self)
        return super().fuse(verbose=verbose)


def _snapshot_optimizer_state(value: Any) -> Any:
    """Copy optimizer tensors to CPU without the upstream FP16 compression."""
    if isinstance(value, torch.Tensor):
        dtype = torch.float32 if value.dtype in {torch.float16, torch.bfloat16} else value.dtype
        return value.detach().to(device="cpu", dtype=dtype, copy=True)
    if isinstance(value, Mapping):
        return {key: _snapshot_optimizer_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_snapshot_optimizer_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_snapshot_optimizer_state(item) for item in value)
    return deepcopy(value)


def _snapshot_fp32_model(model: nn.Module) -> nn.Module:
    """Keep large but finite BN statistics representable in checkpoint storage."""
    return deepcopy(model).float().cpu()


def _assert_finite_checkpoint(checkpoint: Mapping[str, Any]) -> None:
    """Reject invalid snapshots before a healthy checkpoint can be overwritten.

    Snapshots are on CPU, so this performs no extra per-minibatch device sync.
    Parameters and all buffers, including nonpersistent ones, are checked.
    No value is clipped, replaced or repaired.
    """
    failures: list[str] = []

    def check_tensor(path: str, tensor: torch.Tensor) -> None:
        if (tensor.is_floating_point() or tensor.is_complex()) and not bool(torch.isfinite(tensor).all().item()):
            failures.append(path)

    for key in ("model", "ema"):
        model = checkpoint.get(key)
        if isinstance(model, nn.Module):
            for name, tensor in model.named_parameters():
                check_tensor(f"{key}.{name}", tensor)
            for name, tensor in model.named_buffers():
                check_tensor(f"{key}.{name}", tensor)

    def check_tree(path: str, value: Any) -> None:
        if isinstance(value, torch.Tensor):
            check_tensor(path, value)
        elif isinstance(value, float) and not math.isfinite(value):
            failures.append(path)
        elif isinstance(value, Mapping):
            for key, item in value.items():
                check_tree(f"{path}.{key}", item)
        elif isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                check_tree(f"{path}.{index}", item)

    check_tree("optimizer", checkpoint.get("optimizer"))
    check_tree("scaler", checkpoint.get("scaler"))
    if failures:
        shown = ", ".join(failures[:8])
        raise FloatingPointError(f"Refusing to save non-finite checkpoint tensors ({len(failures)}): {shown}; "
                                 "existing checkpoint files were preserved")


def _atomic_checkpoint_write(path: str | Path, data: bytes) -> int:
    """Write a complete sibling temporary file, then atomically replace its target."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp",
                                                 dir=str(destination.parent))
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            count = stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        return count
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                LOGGER.warning("Could not remove temporary checkpoint %s", temporary, exc_info=True)


def _serialize_checked_checkpoint(checkpoint: Mapping[str, Any], buffer: Any) -> None:
    _assert_finite_checkpoint(checkpoint)
    torch.save(checkpoint, buffer)


def _save_checked_checkpoint(checkpoint: Mapping[str, Any], destination: str | Path) -> None:
    import io

    buffer = io.BytesIO()
    _serialize_checked_checkpoint(checkpoint, buffer)
    _atomic_checkpoint_write(destination, buffer.getvalue())


@lru_cache(maxsize=None)
def _clone_precision_method(original: Any, operation: str) -> Any:
    """Isolate the pinned upstream policy while changing only storage precision."""
    if ultralytics.__version__ != TESTED_VERSION:
        raise RuntimeError(f"FP32 checkpoint policy requires ultralytics=={TESTED_VERSION}")
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    counts: dict[str, int] = {}

    class _PrecisionExtension(ast.NodeTransformer):
        def mark(self, name: str) -> None:
            counts[name] = counts.get(name, 0) + 1

        def visit_Call(self, node: ast.Call) -> ast.AST:
            self.generic_visit(node)
            if operation == "save":
                if isinstance(node.func, ast.Attribute) and node.func.attr == "half":
                    receiver = node.func.value
                    if not (isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Name)
                            and receiver.func.id == "deepcopy" and len(receiver.args) == 1):
                        raise RuntimeError("Upstream EMA snapshot changed; audit the FP32 checkpoint policy")
                    self.mark("ema")
                    return ast.copy_location(ast.Call(ast.Name("_snapshot_fp32_model", ast.Load()),
                                                      receiver.args, []), node)
                if isinstance(node.func, ast.Name) and node.func.id == "convert_optimizer_state_dict_to_fp16":
                    receiver = node.args[0]
                    if not (isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Name)
                            and receiver.func.id == "deepcopy" and len(receiver.args) == 1):
                        raise RuntimeError("Upstream optimizer snapshot changed; audit the FP32 checkpoint policy")
                    self.mark("optimizer")
                    return ast.copy_location(ast.Call(ast.Name("_snapshot_optimizer_state", ast.Load()),
                                                      receiver.args, []), node)
                if isinstance(node.func, ast.Attribute) and node.func.attr == "write_bytes":
                    self.mark("atomic")
                    return ast.copy_location(ast.Call(ast.Name("_atomic_checkpoint_write", ast.Load()),
                                                      [node.func.value, *node.args], node.keywords), node)
            elif operation == "strip" and isinstance(node.func, ast.Attribute) and node.func.attr == "half":
                self.mark("model")
                node.func.attr = "float"
            if (operation in {"save", "strip"} and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch"
                    and node.func.attr == "save"):
                self.mark("serialize")
                node.func = ast.Name("_serialize_checked_checkpoint" if operation == "save"
                                     else "_save_checked_checkpoint", ast.Load())
            if operation == "final" and isinstance(node.func, ast.Name) and node.func.id == "strip_optimizer":
                self.mark("strip")
            return node

    tree = _PrecisionExtension().visit(tree)
    expected = {"save": {"ema": 1, "optimizer": 1, "serialize": 1, "atomic": 3},
                "strip": {"model": 1, "serialize": 1}, "final": {"strip": 2}}[operation]
    if counts != expected:
        raise RuntimeError(f"Upstream {operation} changed: expected {expected}, found {counts}; "
                           "audit the FP32 checkpoint policy")
    if operation == "strip":
        # Audit before stripping clears optimizer/EMA fields, and before any
        # replacement of the original on-disk checkpoint can take place.
        function = tree.body[0]
        if not isinstance(function, ast.FunctionDef):
            raise RuntimeError("Upstream strip_optimizer is no longer a Python function")
        for index, statement in enumerate(function.body):
            if (isinstance(statement, ast.If) and isinstance(statement.test, ast.Call)
                    and isinstance(statement.test.func, ast.Attribute)
                    and isinstance(statement.test.func.value, ast.Name)
                    and statement.test.func.value.id == "x" and statement.test.func.attr == "get"):
                function.body.insert(index, ast.Expr(ast.Call(ast.Name("_assert_finite_checkpoint", ast.Load()),
                                                              [ast.Name("x", ast.Load())], [])))
                break
        else:
            raise RuntimeError("Upstream strip_optimizer structure changed; audit the FP32 checkpoint policy")
    ast.fix_missing_locations(tree)
    namespace = dict(original.__globals__)
    namespace.update(_snapshot_fp32_model=_snapshot_fp32_model,
                     _snapshot_optimizer_state=_snapshot_optimizer_state,
                     _serialize_checked_checkpoint=_serialize_checked_checkpoint,
                     _atomic_checkpoint_write=_atomic_checkpoint_write,
                     _assert_finite_checkpoint=_assert_finite_checkpoint,
                     _save_checked_checkpoint=_save_checked_checkpoint,
                     strip_optimizer=_strip_optimizer_fp32)
    exec(compile(tree, f"<dg_fp32_{operation}>", "exec"), namespace)
    return namespace[original.__name__]


def _strip_optimizer_fp32(f: str | Path = "best.pt", s: str = "",
                          updates: dict[str, Any] | None = None) -> dict[str, Any]:
    return _clone_precision_method(torch_utils.strip_optimizer, "strip")(f, s, updates)


class DgDetectionTrainer(DetectionTrainer):
    def __init__(self, *args: Any, dg_runtime: dict[str, Any] | None = None, **kwargs: Any) -> None:
        self.dg_runtime = deepcopy(dg_runtime or {})
        super().__init__(*args, **kwargs)

    def check_resume(self, overrides: dict[str, Any]) -> None:
        super().check_resume(overrides)
        if not self.resume:
            return
        runtime = getattr(self, "dg_runtime", {})
        recovery = runtime.get("resume_overrides", {})
        if not isinstance(recovery, dict) or set(recovery) - {"amp", "lr0", "nbs", "workers"}:
            raise ValueError("resume_overrides supports only amp, lr0, nbs and workers")
        for key, value in recovery.items():
            if key == "amp" and not isinstance(value, bool):
                raise ValueError("Resume AMP override must be a boolean")
            if key == "lr0" and (isinstance(value, bool) or not isinstance(value, (int, float))
                                 or not math.isfinite(value) or value <= 0):
                raise ValueError("Resume lr0 must be finite and positive")
            if key in {"nbs", "workers"} and (isinstance(value, bool) or not isinstance(value, int)
                                              or value < (1 if key == "nbs" else 0)):
                raise ValueError(f"Invalid resume {key} override")
            setattr(self.args, key, value)
        self.dg_resume_overrides = dict(recovery)
        name = runtime.get("resume_name")
        if name:
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
                raise ValueError("--resume-name must be a simple run name, without directory separators")
            source_dir = Path(self.args.save_dir).resolve()
            destination = resolve_path(self.args.project) / name
            if destination.resolve() != source_dir and destination.exists() and any(destination.iterdir()):
                raise FileExistsError(f"Recovery directory is not empty: {destination}; choose another --resume-name")
            self.args.name, self.args.save_dir = name, str(destination)
            self.args.exist_ok = True
            LOGGER.info("Resume output directory: %s (checkpoint source: %s)", destination, source_dir)
        LOGGER.info("Effective resume overrides: %s", recovery)

    def _load_checkpoint_state(self, ckpt: dict[str, Any]) -> None:
        super()._load_checkpoint_state(ckpt)
        recovery = getattr(self, "dg_resume_overrides", {})
        if "lr0" in recovery:
            previous_lr0 = float(ckpt.get("train_args", {}).get("lr0", self.args.lr0))
            ratio = float(self.args.lr0) / previous_lr0
            bases = []
            for group in self.optimizer.param_groups:
                base = float(group.get("initial_lr", previous_lr0)) * ratio
                group["initial_lr"] = base
                group["lr"] = float(group["lr"]) * ratio
                bases.append(base)
            self.scheduler.base_lrs = bases
            LOGGER.info("Restored optimizer moments; rebased learning-rate schedule from %g to %g",
                        previous_lr0, self.args.lr0)

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0,
                       mode: str = "train") -> Any:
        if mode == "val":
            # Upstream doubles validation batch. DCNv3 sampling remains FP32
            # under AMP, so keep validation within the training batch budget.
            per_device_batch = max(1, self.batch_size // max(1, self.world_size))
            batch_size = min(batch_size, per_device_batch)
        return super().get_dataloader(dataset_path, batch_size, rank, mode)

    def _mark_validation(self) -> None:
        self.dg_last_batch = {
            "phase": "validation",
            "epoch": int(getattr(self, "epoch", 0)) + 1,
            "batch_size": getattr(getattr(self, "test_loader", None), "batch_size", None),
            "note": "Validation minibatch image paths are unavailable; this is not the last training batch.",
        }

    def validate(self) -> Any:
        self._mark_validation()
        # BaseValidator forces half() on the live EMA whenever trainer.amp=True.
        # Large finite FP32 running_var would become Inf permanently. Training
        # autocast and the scaler remain enabled outside this validation scope.
        training_amp = getattr(self, "amp", False)
        self.amp = False
        try:
            return super().validate()
        finally:
            self.amp = training_amp

    def final_eval(self) -> None:
        self._mark_validation()
        training_amp = getattr(self, "amp", False)
        self.amp = False
        validator = getattr(self, "validator", None)
        if validator is not None:
            validator.args.half = False
        try:
            upstream = super().final_eval
            # Resolve the bound method dynamically to preserve custom callable
            # wrappers; ordinary Ultralytics methods use isolated globals.
            if inspect.ismethod(upstream):
                return _clone_precision_method(upstream.__func__, "final")(self)
            return upstream()
        finally:
            self.amp = training_amp

    def save_model(self) -> None:
        upstream = super().save_model
        return _clone_precision_method(upstream.__func__, "save")(self)

    def preprocess_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        # Keep CPU metadata only: retaining a batch tensor here would extend its
        # lifetime and increase the very memory pressure this record diagnoses.
        self._dg_batch_counter = getattr(self, "_dg_batch_counter", 0) + 1
        self.dg_last_batch = {
            "phase": "train",
            "global_batch": self._dg_batch_counter,
            "epoch": int(getattr(self, "epoch", 0)) + 1,
            "input_shape_before_preprocess": list(batch["img"].shape),
            "instances": int(batch["cls"].shape[0]),
            "image_files": [str(path) for path in batch.get("im_file", [])],
        }
        result = super().preprocess_batch(batch)
        self.dg_last_batch["input_shape"] = list(result["img"].shape)
        return result

    def get_model(self, cfg: Any = None, weights: Any = None, verbose: bool = True) -> nn.Module:
        model = DgDetectionModel(cfg, ch=self.data.get("channels", 3), nc=self.data["nc"], verbose=verbose)
        if weights is not None:
            model.load(weights)
        return model


class DgYOLO(YOLO):
    @property
    def task_map(self) -> dict:
        mapping = super().task_map
        mapping["detect"] = dict(mapping["detect"], model=DgDetectionModel, trainer=DgDetectionTrainer)
        return mapping


def load_model(model: str | Path = "configs/yolo11n-dg.yaml", **kwargs: Any) -> DgYOLO:
    register_modules()
    path = resolve_path(model)
    # Known Ultralytics weight asset names may be downloaded on explicit request.
    value = str(path) if path.exists() else str(model)
    return DgYOLO(value, task="detect", **kwargs)


def build_model(config: str | Path, ablation: str = "full", nc: int = 3,
                output: str | Path | None = None, **switches: Any) -> DgYOLO:
    if ablation not in ABLATIONS:
        raise ValueError(f"Unknown ablation: {ablation}")
    d = load_yaml(config)
    d["nc"] = nc
    d.setdefault("dg", {}).update(ABLATIONS[ablation])
    d["dg"].update({k: v for k, v in switches.items() if v is not None})
    d = expand_config(d)
    import yaml
    destination = resolve_path(output or ROOT / ".cache" / "models" / f"yolo11n-{ablation}.yaml")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return load_model(destination)
````

## predict.py

````python
"""Run the detection frontend and write original-pixel SAM2 prompts as JSONL."""
from __future__ import annotations

import argparse
import json
import logging
import os

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from models.yolo11n_dg import load_model
from utils.box_prompt import result_to_prompt_record
from utils.common import ensure_conda, resolve_path

LOGGER = logging.getLogger("dg_yolo.predict")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="runs/dynamic_yolo/yolo11n_dg/weights/best.pt")
    parser.add_argument("--source", required=True, help="Image, directory, video, stream URL, or camera index.")
    parser.add_argument("--output", default="runs/predict/prompts.jsonl")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default="0")
    parser.add_argument("--classes", type=int, nargs="+", help="Class IDs to keep; all classes by default.")
    parser.add_argument("--vid-stride", type=int, default=1)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--save", action="store_true", help="Save annotated images/videos using Ultralytics.")
    parser.add_argument("--project", default="runs/predict")
    parser.add_argument("--name", default="dynamic")
    parser.add_argument("--half", action="store_true", help="Use FP16 on a supported CUDA backend.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ensure_conda()
    model = load_model(args.model)
    output = resolve_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    source: str | int = int(args.source) if args.source.isdigit() else args.source
    # Streaming prevents accumulating video frames or webcam results in RAM.
    results = model.predict(
        source=source,
        stream=True,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        classes=args.classes,
        vid_stride=args.vid_stride,
        max_det=args.max_det,
        save=args.save,
        project=args.project,
        name=args.name,
        half=args.half,
        verbose=False,
    )
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        try:
            for frame_index, result in enumerate(results):
                record = result_to_prompt_record(result, frame_index)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                count += 1
        except KeyboardInterrupt:
            LOGGER.info("Prediction interrupted; %d completed frames remain saved.", count)
        finally:
            if hasattr(results, "close"):
                results.close()
    LOGGER.info("Saved %d frame records with pixel-coordinate boxes to %s", count, output)


if __name__ == "__main__":
    main()
````

## reports/checkpoint_nan_initial.json

````json
[
  {
    "file": "runs\\dynamic_yolo\\yolo11n_dg_b4\\weights\\best.pt",
    "epoch": 33,
    "completed": 34,
    "optimizer_present": true,
    "bad_model": [
      {
        "name": "model.20.conv1.bn.running_var",
        "kind": "buffer",
        "dtype": "torch.float16",
        "nan": 0,
        "inf": 3
      }
    ],
    "high_finite": [],
    "bad_optimizer": [],
    "bad_optimizer_count": 0
  },
  {
    "file": "runs\\dynamic_yolo\\yolo11n_dg_b4\\weights\\epoch0.pt",
    "epoch": 0,
    "completed": 1,
    "optimizer_present": true,
    "bad_model": [],
    "high_finite": [],
    "bad_optimizer": [],
    "bad_optimizer_count": 0
  },
  {
    "file": "runs\\dynamic_yolo\\yolo11n_dg_b4\\weights\\epoch10.pt",
    "epoch": 10,
    "completed": 11,
    "optimizer_present": true,
    "bad_model": [],
    "high_finite": [],
    "bad_optimizer": [],
    "bad_optimizer_count": 0
  },
  {
    "file": "runs\\dynamic_yolo\\yolo11n_dg_b4\\weights\\epoch20.pt",
    "epoch": 20,
    "completed": 21,
    "optimizer_present": true,
    "bad_model": [],
    "high_finite": [
      {
        "name": "model.20.conv1.bn.running_var",
        "absmax": 64864.0,
        "kind": "buffer"
      }
    ],
    "bad_optimizer": [],
    "bad_optimizer_count": 0
  },
  {
    "file": "runs\\dynamic_yolo\\yolo11n_dg_b4\\weights\\epoch30.pt",
    "epoch": 30,
    "completed": 31,
    "optimizer_present": true,
    "bad_model": [
      {
        "name": "model.20.conv1.bn.running_var",
        "kind": "buffer",
        "dtype": "torch.float16",
        "nan": 0,
        "inf": 3
      }
    ],
    "high_finite": [],
    "bad_optimizer": [],
    "bad_optimizer_count": 0
  },
  {
    "file": "runs\\dynamic_yolo\\yolo11n_dg_b4\\weights\\epoch40.pt",
    "epoch": 40,
    "completed": 41,
    "optimizer_present": true,
    "bad_model": [
      {
        "name": "model.10.m.0.ffn.0.bn.running_var",
        "kind": "buffer",
        "dtype": "torch.float16",
        "nan": 0,
        "inf": 1
      },
      {
        "name": "model.20.conv1.bn.running_var",
        "kind": "buffer",
        "dtype": "torch.float16",
        "nan": 0,
        "inf": 3
      },
      {
        "name": "model.23.conv1.bn.running_var",
        "kind": "buffer",
        "dtype": "torch.float16",
        "nan": 0,
        "inf": 1
      }
    ],
    "high_finite": [],
    "bad_optimizer": [],
    "bad_optimizer_count": 0
  },
  {
    "file": "runs\\dynamic_yolo\\yolo11n_dg_b4\\weights\\last.pt",
    "epoch": 44,
    "completed": 45,
    "optimizer_present": true,
    "bad_model": [
      {
        "name": "model.10.m.0.ffn.0.bn.running_var",
        "kind": "buffer",
        "dtype": "torch.float16",
        "nan": 0,
        "inf": 2
      },
      {
        "name": "model.20.conv1.bn.running_var",
        "kind": "buffer",
        "dtype": "torch.float16",
        "nan": 0,
        "inf": 3
      },
      {
        "name": "model.23.conv1.bn.running_var",
        "kind": "buffer",
        "dtype": "torch.float16",
        "nan": 0,
        "inf": 1
      }
    ],
    "high_finite": [],
    "bad_optimizer": [],
    "bad_optimizer_count": 0
  }
]
````

## reports/cuda_failure_20261007.json

````json
{
  "schema_version": 1,
  "incident_date_local": "2026-10-07",
  "timezone": "Asia/Shanghai",
  "report_kind": "manual_investigation_summary",
  "failed_run": "runs/dynamic_yolo/yolo11n_dg",
  "evidence_files": [
    "runs/dynamic_yolo/yolo11n_dg/args.yaml",
    "runs/dynamic_yolo/yolo11n_dg/environment.json",
    "runs/dynamic_yolo/yolo11n_dg/training.log"
  ],
  "actual_training_config": {
    "ablation": "full",
    "repconv": true,
    "dcnv3": true,
    "dyhead": true,
    "p2": true,
    "dcn_backend": "auto",
    "imgsz": 640,
    "physical_batch": 8,
    "nominal_batch": 16,
    "accumulation_after_warmup": 2,
    "warmup_epochs": 3,
    "amp": true,
    "workers": 8,
    "seed": 0,
    "deterministic": true,
    "requested_epochs": 200
  },
  "failure": {
    "training_started_local": "2026-10-07 09:00:32",
    "error_logged_local": "2026-10-07 09:20:07",
    "message": "CUDA error: unknown error",
    "completed_epochs": 0,
    "epoch_display": "1/200",
    "last_batch_display": 3105,
    "total_batches_display": 3218,
    "last_gpu_mem_display": "14.4G",
    "progress_display_provenance": "User-provided terminal progress; not present in the FileHandler log",
    "gpu_mem_definition": "torch.cuda.memory_reserved() / 2**30 in installed Ultralytics trainer._get_memory()",
    "last_reserved_GiB_approx": 14.4,
    "physical_vram_GiB": 12.0,
    "memory_allocated_at_failure_bytes": null,
    "dedicated_gpu_memory_at_failure_bytes": null,
    "shared_gpu_memory_at_failure_bytes": null,
    "full_traceback_in_old_training_log": false,
    "checkpoint_directory_empty": true,
    "resume_available": false,
    "root_cause": "unconfirmed",
    "possible_factors": [
      "Allocator memory pressure or system-memory fallback",
      "Native CUDA kernel execution failure",
      "Driver/device state failure or unobserved timeout/reset"
    ],
    "not_established": [
      "Explicit CUDA out-of-memory error",
      "Actual shared/system-memory fallback during the failed batch",
      "TDR or driver reset at failure time",
      "Non-finite DCNv3 offsets, masks, or features at failure time",
      "Driver version change caused the failure"
    ]
  },
  "existing_environment": {
    "conda_environment": "yolov11",
    "conda_prefix": "C:\\Users\\13554\\.conda\\envs\\yolov11",
    "python": "3.10.19",
    "torch": "2.1.2+cu118",
    "torch_cuda_runtime": "11.8",
    "torchvision": "0.16.2+cu118",
    "ultralytics": "8.3.231",
    "gpu": "NVIDIA GeForce RTX 3080 Ti",
    "physical_vram_GiB": 12.0,
    "current_driver_version_observed": "610.60",
    "previous_project_report_driver_version": "595.95",
    "driver_change_causation_established": false,
    "official_dcnv3_extension": "Unavailable in failed run; auto attempted fallback",
    "minimal_cuda_forward_backward_current_probe": "passed",
    "minimal_probe_provenance": "Root agent's current environment investigation",
    "minimal_probe_limit": "Small tensor execution does not verify complete detector training or long-run stability",
    "cuda_or_core_package_reinstalled": false
  },
  "windows_event_review": {
    "provenance": "Root agent's read-only current investigation",
    "window_start_local": "2026-10-07 09:10:00",
    "window_end_local": "2026-10-07 09:25:00",
    "system_records_examined": 76,
    "matching_display_nvlddmkm_whea_or_4101_records_found": 0,
    "matching_kernel_or_wer_report_seen": false,
    "limitation": "Absence of matching reviewed events does not rule out GPU execution failure or an unrecorded reset"
  },
  "recovery_configuration": {
    "preset": "configs/train-rtx3080ti.yaml",
    "physical_batch": 4,
    "nominal_batch": 16,
    "accumulation_after_warmup": 4,
    "imgsz": 640,
    "full_architecture_preserved": true,
    "amp": true,
    "workers": 2,
    "dcn_backend": "torchvision",
    "cuda_memory_fraction": 0.85,
    "allocator_budget_GiB_approx": 10.2,
    "training_command": "python train.py --config configs/train-rtx3080ti.yaml --name yolo11n_dg_b4",
    "lower_batch_command": "python train.py --config configs/train-rtx3080ti.yaml --batch 2 --accumulate 8 --name yolo11n_dg_b2",
    "debug_subset_command": "python train.py --config configs/train-rtx3080ti.yaml --cuda-debug --fraction 0.02 --workers 0 --name debug_cuda_b4",
    "new_failure_artifact": "failure.json in the new run directory, with full traceback, batch and last cached memory sample",
    "new_memory_sampling_artifact": "cuda_memory.jsonl in the new run directory",
    "memory_log_interval_batches": 100,
    "new_preset_complete_epoch_validation": "Passed limited one-epoch 16-image and verified 256-image runs at 640; full-dataset and 200-epoch stability unproven",
    "full_200_epoch_training_launched_by_investigation": false,
    "tdr_registry_modified": false,
    "pure_pytorch_fallback_warning": "Explicit FP32 B*C*H*W*K sampled tensor may require more memory; compare measured peaks at low batch instead of assuming it saves memory"
  },
  "recovery_smoke_validation": {
    "date_local": "2026-10-08",
    "status": "passed",
    "run": "runs/dynamic_yolo/smoke_full_640_b4",
    "train_images": 16,
    "validation_images": 4,
    "epochs": 1,
    "train_minibatches": 4,
    "imgsz": 640,
    "ablation": "full",
    "p2": true,
    "dcn_backend": "torchvision",
    "physical_batch": 4,
    "nominal_batch": 16,
    "workers": 0,
    "warmup_epochs": 0,
    "amp": true,
    "pretrained_matched_tensors": 448,
    "elapsed_seconds": 14.2,
    "peak_allocated_GiB": 1.702169418334961,
    "peak_reserved_GiB": 2.294921875,
    "num_ooms": 0,
    "num_alloc_retries": 0,
    "training_completed": true,
    "epoch_validation_completed": true,
    "final_reloaded_best_validation_completed": true,
    "best_and_last_saved": true,
    "csv_and_tensorboard_saved": true,
    "memory_report": "runs/dynamic_yolo/smoke_full_640_b4/cuda_memory_summary.json",
    "limitation": "Four training minibatches validate functionality, not the full training set or 200-epoch stability"
  },
  "additional_debug_validation": {
    "status": "training_and_epoch_validation_passed_but_final_warmup_failed",
    "run": "runs/dynamic_yolo/smoke_full_640_b4_64steps",
    "provenance": "Root agent's measured 256-image current diagnostic run",
    "train_images": 256,
    "validation_images": 8,
    "train_minibatches_completed": 64,
    "train_minibatches_total": 64,
    "imgsz": 640,
    "physical_batch": 4,
    "nominal_batch": 16,
    "ablation": "full",
    "p2": true,
    "reserved_GiB_approx": 2.0742,
    "peak_allocated_GiB_approx": 1.72555,
    "num_ooms": 0,
    "num_alloc_retries": 0,
    "epoch_validation_completed": true,
    "final_reloaded_best_validation_completed": false,
    "failure_phase": "AutoBackend.warmup before DCNv3 sampling",
    "failure_detected": "Non-finite projected features under strict numerical checks",
    "confirmed_input_issue": "Installed Ultralytics 8.3.231 AutoBackend.warmup constructs an uninitialized torch.empty dummy input",
    "saved_best_nonfinite_checkpoint_tensors": [],
    "saved_best_cpu_zero_input_64x64_forward_finite": true,
    "warmup_fix_verified_by_fresh_complete_run": true,
    "warmup_input_patch_applied": true,
    "warmup_patch_cpu_tests_passed": 6,
    "warmup_patch_scope": "Zero artificial warmup input only for nn.Module models containing DCNv3 or TorchScript modules identified as DCNv3; preserve ordinary baseline and NMS warmup",
    "fresh_verification_run": "runs/dynamic_yolo/smoke_full_640_b4_verified",
    "fresh_verification_run_status": "passed",
    "original_mid_training_crash_explained_by_this_issue": false,
    "limitation": "Training and epoch validation success do not make this partially failed diagnostic run a complete pass"
  },
  "verified_debug_validation": {
    "date_local": "2026-10-08",
    "status": "passed",
    "run": "runs/dynamic_yolo/smoke_full_640_b4_verified",
    "train_images": 256,
    "validation_images": 8,
    "epochs": 1,
    "train_minibatches_completed": 64,
    "train_minibatches_total": 64,
    "imgsz": 640,
    "ablation": "full",
    "repconv": true,
    "dcnv3": true,
    "dyhead": true,
    "p2": true,
    "dcn_backend": "torchvision",
    "physical_batch": 4,
    "nominal_batch": 16,
    "workers": 0,
    "warmup_epochs": 0,
    "amp": true,
    "cuda_debug": true,
    "cuda_memory_fraction": 0.85,
    "elapsed_seconds": 43.0,
    "peak_allocated_GiB": 1.7155380249023438,
    "peak_reserved_GiB": 2.30859375,
    "training_reserved_plateau_GiB": 2.064453125,
    "num_ooms": 0,
    "num_alloc_retries": 0,
    "training_completed": true,
    "epoch_validation_completed": true,
    "final_reloaded_best_validation_completed": true,
    "final_validation_images": 8,
    "final_validation_minibatches": 2,
    "best_and_last_saved": true,
    "best_checkpoint_bytes": 6941872,
    "last_checkpoint_bytes": 6941872,
    "epoch0_checkpoint_with_optimizer_saved": true,
    "csv_and_tensorboard_saved": true,
    "tensorboard_event_bytes": 1262,
    "memory_report": "runs/dynamic_yolo/smoke_full_640_b4_verified/cuda_memory_summary.json",
    "cuda_or_core_package_versions_changed": false,
    "original_mid_training_crash_root_cause_confirmed": false,
    "limitation": "64 batches verify the corrected limited workflow, not the original failure at batch 3105 or full-dataset/200-epoch stability"
  },
  "cpu_regression_validation": {
    "provenance": "Root agent's final current CPU regression suite",
    "tests_passed": 96,
    "elapsed_seconds": 8.13,
    "warnings": "One expected TracerWarning from export tracing"
  },
  "sources": [
    "https://docs.pytorch.org/docs/2.1/notes/cuda.html#memory-management",
    "https://docs.pytorch.org/docs/2.1/notes/cuda.html#asynchronous-execution",
    "https://docs.pytorch.org/docs/2.1/generated/torch.cuda.set_per_process_memory_fraction.html",
    "https://docs.nvidia.com/cuda/archive/11.8.0/cuda-driver-api/group__CUDA__TYPES.html",
    "https://nvidia.custhelp.com/app/answers/detail/a_id/5490/kw/caching/related/1",
    "https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/",
    "https://learn.microsoft.com/en-us/windows-hardware/drivers/display/timeout-detection-and-recovery",
    "https://learn.microsoft.com/en-us/windows-hardware/drivers/display/tdr-registry-keys"
  ]
}
````

## reports/dataset_audit.json

````json
{
  "yaml": "E:\\VSLAM_ZHL\\dg_yolo\\.cache\\data\\data-7f99dc51b0.yaml",
  "path": "E:\\VSLAM_ZHL\\Dynamic-SLAM-YOLO",
  "names": [
    "person",
    "cat",
    "dog"
  ],
  "splits": {
    "train": {
      "images": 25740,
      "instances": {
        "person": 166903,
        "cat": 2696,
        "dog": 3139
      },
      "empty_negative_labels": 1800,
      "missing_labels": 0,
      "missing_label_examples": [],
      "invalid_files": 0,
      "error_examples": [],
      "duplicate_label_rows": 1
    },
    "val": {
      "images": 2860,
      "instances": {
        "person": 17856,
        "cat": 328,
        "dog": 335
      },
      "empty_negative_labels": 200,
      "missing_labels": 0,
      "missing_label_examples": [],
      "invalid_files": 0,
      "error_examples": [],
      "duplicate_label_rows": 0
    }
  },
  "same_path_split_overlap": {
    "train/val": 0
  },
  "leakage_note": "Path overlap is checked; temporal/content leakage requires sequence manifests or hashes."
}
````

## reports/deployment_validation.json

````json
{
  "status": "passed",
  "tests": [
    {
      "format": "onnx_static",
      "input_shape": [
        1,
        3,
        128,
        128
      ],
      "output_shape": [
        1,
        7,
        1360
      ],
      "max_absolute_error": 0.00018310546875,
      "passed": true
    },
    {
      "format": "torchscript_static",
      "input_shape": [
        1,
        3,
        128,
        128
      ],
      "output_shape": [
        1,
        7,
        1360
      ],
      "max_absolute_error": 0.0,
      "passed": true
    },
    {
      "format": "onnx_dynamic",
      "input_shape": [
        1,
        3,
        96,
        160
      ],
      "output_shape": [
        1,
        7,
        1275
      ],
      "max_absolute_error": 0.0001678466796875,
      "passed": true
    },
    {
      "format": "onnx_dynamic",
      "input_shape": [
        2,
        3,
        128,
        160
      ],
      "output_shape": [
        2,
        7,
        1700
      ],
      "max_absolute_error": 0.00145721435546875,
      "passed": true
    },
    {
      "format": "onnx_dynamic",
      "input_shape": [
        1,
        3,
        192,
        256
      ],
      "output_shape": [
        1,
        7,
        4080
      ],
      "max_absolute_error": 0.00030517578125,
      "passed": true
    },
    {
      "format": "onnx_dynamic",
      "input_shape": [
        1,
        3,
        640,
        640
      ],
      "output_shape": [
        1,
        7,
        34000
      ],
      "max_absolute_error": 0.00128173828125,
      "passed": true
    }
  ],
  "dcn_count": 4,
  "dcn_backend": "pytorch",
  "learned_offsets_preserved": true,
  "repconv_fused": true,
  "torch": "2.1.2+cu118",
  "onnx": "1.19.1",
  "onnxruntime": "1.23.2",
  "provider": "CPUExecutionProvider",
  "tensorrt": "not_installed_not_tested",
  "checkpoint": "E:\\VSLAM_ZHL\\dg_yolo\\runs\\deployment_verified\\detector_static.pt",
  "tolerance": {
    "absolute": 0.0003,
    "relative": 0.0002
  }
}
````

## reports/environment.json

````json
{
  "recorded_utc": "2026-10-07T00:52:12.203754+00:00",
  "python": {
    "version": "3.10.19 | packaged by Anaconda, Inc. | (main, Oct 21 2025, 16:41:31) [MSC v.1929 64 bit (AMD64)]",
    "executable": "C:\\Users\\13554\\.conda\\envs\\yolov11\\python.exe",
    "prefix": "C:\\Users\\13554\\.conda\\envs\\yolov11",
    "conda_prefix_env": "C:\\Users\\13554\\.conda\\envs\\yolov11",
    "conda_environment": true
  },
  "platform": "Windows-10-10.0.26200-SP0",
  "packages": {
    "torch": {
      "version": "2.1.2+cu118",
      "location": "C:\\Users\\13554\\.conda\\envs\\yolov11\\lib\\site-packages"
    },
    "torchvision": {
      "version": "0.16.2+cu118",
      "location": "C:\\Users\\13554\\.conda\\envs\\yolov11\\lib\\site-packages"
    },
    "ultralytics": {
      "version": "8.3.231",
      "location": "C:\\Users\\13554\\.conda\\envs\\yolov11\\lib\\site-packages"
    },
    "numpy": {
      "version": "1.26.4",
      "location": "C:\\Users\\13554\\.conda\\envs\\yolov11\\lib\\site-packages"
    },
    "opencv-python": {
      "version": "4.12.0.88",
      "location": "C:\\Users\\13554\\.conda\\envs\\yolov11\\lib\\site-packages"
    },
    "onnx": {
      "version": "1.19.1",
      "location": "C:\\Users\\13554\\.conda\\envs\\yolov11\\lib\\site-packages"
    },
    "onnxruntime": {
      "version": "1.23.2",
      "location": "C:\\Users\\13554\\.conda\\envs\\yolov11\\lib\\site-packages"
    },
    "onnxruntime-gpu": {
      "version": "1.23.2",
      "location": "C:\\Users\\13554\\.conda\\envs\\yolov11\\lib\\site-packages"
    },
    "onnxslim": {
      "version": "0.1.75",
      "location": "C:\\Users\\13554\\.conda\\envs\\yolov11\\lib\\site-packages"
    },
    "tensorboard": {
      "version": "2.21.0",
      "location": "C:\\Users\\13554\\.conda\\envs\\yolov11\\lib\\site-packages"
    },
    "pycocotools": {
      "version": "2.0.11",
      "location": "C:\\Users\\13554\\.conda\\envs\\yolov11\\lib\\site-packages"
    },
    "tensorrt": {
      "installed": false
    },
    "pytest": {
      "version": "8.4.2",
      "location": "C:\\Users\\13554\\.conda\\envs\\yolov11\\lib\\site-packages"
    },
    "DCNv3": {
      "installed": false
    }
  },
  "policy": "Preserve installed Python, torch, torchvision and CUDA; do not reinstall CUDA.",
  "torch": {
    "version": "2.1.2+cu118",
    "cuda_runtime": "11.8",
    "cudnn": 8700,
    "cuda_available": true,
    "cuda_device_count": 1,
    "compiled_cuda_arches": [
      "sm_37",
      "sm_50",
      "sm_60",
      "sm_61",
      "sm_70",
      "sm_75",
      "sm_80",
      "sm_86",
      "sm_90",
      "compute_37"
    ],
    "gpus": [
      {
        "index": 0,
        "name": "NVIDIA GeForce RTX 3080 Ti",
        "memory_GiB": 12.0,
        "compute_capability": "8.6"
      }
    ],
    "gpu_matmul_ok": true
  },
  "torchvision": {
    "version": "0.16.2+cu118",
    "nms_cpu_ok": true,
    "deform_conv2d_cpu_forward_backward_ok": true,
    "deform_conv2d_cuda_forward_backward_ok": true
  },
  "nvidia-smi": {
    "command": [
      "C:\\Windows\\system32\\nvidia-smi.EXE",
      "--query-gpu=name,driver_version,memory.total",
      "--format=csv,noheader"
    ],
    "returncode": 0,
    "stdout": "NVIDIA GeForce RTX 3080 Ti, 595.95, 12288 MiB",
    "stderr": "",
    "full_driver_report": {
      "command": [
        "C:\\Windows\\system32\\nvidia-smi.EXE"
      ],
      "returncode": 0,
      "stdout": "Wed Oct  7 08:52:14 2026       \n+-----------------------------------------------------------------------------------------+\n| NVIDIA-SMI 595.95                 Driver Version: 595.95         CUDA Version: 13.2     |\n+-----------------------------------------+------------------------+----------------------+\n| GPU  Name                  Driver-Model | Bus-Id          Disp.A | Volatile Uncorr. ECC |\n| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |\n|                                         |                        |               MIG M. |\n|=========================================+========================+======================|\n|   0  NVIDIA GeForce RTX 3080 Ti   WDDM  |   00000000:01:00.0  On |                  N/A |\n| 39%   66C    P2            114W /  350W |    2366MiB /  12288MiB |      3%      Default |\n|                                         |                        |                  N/A |\n+-----------------------------------------+------------------------+----------------------+\n\n+-----------------------------------------------------------------------------------------+\n| Processes:                                                                              |\n|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |\n|        ID   ID                                                               Usage      |\n|=========================================================================================|\n|    0   N/A  N/A           10840    C+G   C:\\Windows\\explorer.exe               N/A      |\n|    0   N/A  N/A           11608    C+G   ...2txyewy\\CrossDeviceResume.exe      N/A      |\n|    0   N/A  N/A           12360    C+G   ...5n1h2txyewy\\TextInputHost.exe      N/A      |\n|    0   N/A  N/A           12524    C+G   ..._cw5n1h2txyewy\\SearchHost.exe      N/A      |\n|    0   N/A  N/A           12604    C+G   ...y\\StartMenuExperienceHost.exe      N/A      |\n|    0   N/A  N/A           13932    C+G   ...0.4129.107\\msedgewebview2.exe      N/A      |\n|    0   N/A  N/A           15568    C+G   ...App_cw5n1h2txyewy\\LockApp.exe      N/A      |\n|    0   N/A  N/A           16620    C+G   ...0.4129.107\\msedgewebview2.exe      N/A      |\n|    0   N/A  N/A           16920    C+G   ...xyewy\\ShellExperienceHost.exe      N/A      |\n|    0   N/A  N/A           17364      C   ...conda\\envs\\yolov11\\python.exe      N/A      |\n|    0   N/A  N/A           19064    C+G   ...8bbwe\\PhoneExperienceHost.exe      N/A      |\n|    0   N/A  N/A           19384    C+G   ...ntrolPanel\\SystemSettings.exe      N/A      |\n|    0   N/A  N/A           19660    C+G   ...em32\\ApplicationFrameHost.exe      N/A      |\n|    0   N/A  N/A           19976    C+G   ...4__w2gh52qy24etm\\Nahimic3.exe      N/A      |\n|    0   N/A  N/A           21832    C+G   ...oginClient\\flutter\\AweSun.exe      N/A      |\n|    0   N/A  N/A           22424    C+G   ...em_tray\\lghub_system_tray.exe      N/A      |\n|    0   N/A  N/A           23412    C+G   ..._8wekyb3d8bbwe\\XboxPcTray.exe      N/A      |\n|    0   N/A  N/A           24376    C+G   D:\\QQ\\QQEX.exe                        N/A      |\n|    0   N/A  N/A           24660    C+G   D:\\QQ\\QQ.exe                          N/A      |\n|    0   N/A  N/A           28184    C+G   ...indows\\System32\\ShellHost.exe      N/A      |\n|    0   N/A  N/A           28656    C+G   ....0.4258.62\\msedgewebview2.exe      N/A      |\n|    0   N/A  N/A           30276    C+G   ...ms\\Microsoft VS Code\\Code.exe      N/A      |\n|    0   N/A  N/A           30572    C+G   ...ms\\Microsoft VS Code\\Code.exe      N/A      |\n|    0   N/A  N/A           32508    C+G   ...t\\Edge\\Application\\msedge.exe      N/A      |\n+-----------------------------------------------------------------------------------------+",
      "stderr": ""
    }
  },
  "nvcc": {
    "command": [
      "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v11.1\\bin\\nvcc.EXE",
      "--version"
    ],
    "returncode": 0,
    "stdout": "nvcc: NVIDIA (R) Cuda compiler driver\nCopyright (c) 2005-2020 NVIDIA Corporation\nBuilt on Mon_Oct_12_20:54:10_Pacific_Daylight_Time_2020\nCuda compilation tools, release 11.1, V11.1.105\nBuild cuda_11.1.relgpu_drvr455TC455_06.29190527_0",
    "stderr": ""
  }
}
````

## reports/installed_torch_constraints.txt

````text
torch==2.1.2+cu118
torchvision==0.16.2+cu118
torchaudio==2.1.2+cu118
numpy==1.26.4
opencv-python==4.12.0.88
````

## reports/nan_recovery_summary.json

````json
{
  "status": "passed",
  "source_checkpoint": "E:\\VSLAM_ZHL\\dg_yolo\\runs\\dynamic_yolo\\yolo11n_dg_b4\\weights\\epoch20.pt",
  "source_sha256": "3df448b03090aeb15f9846510514ee1955af1c7c33efd01988dd5da21baf1e13",
  "prepared_checkpoint": "E:\\VSLAM_ZHL\\dg_yolo\\.cache\\recovery_probe.pt",
  "output_directory": "E:\\VSLAM_ZHL\\dg_yolo\\runs\\recovery_probe\\fp32_resume_probe",
  "source_epoch": 20,
  "source_completed_epochs": 21,
  "schedule_epochs": 200,
  "fixture_selection_note": "Loaded best_fitness is recorded before setting it to -1 solely to guarantee probe best.pt selection.",
  "validation_passes": [
    {
      "training": true,
      "half": false,
      "device": "cuda:0"
    },
    {
      "training": false,
      "half": false,
      "device": "cuda:0"
    }
  ],
  "restored": {
    "start_epoch": 21,
    "next_epoch_human": 22,
    "epochs": 200,
    "amp": false,
    "batch": 4,
    "nbs": 16,
    "accumulate": 4,
    "workers": 0,
    "lr0": 0.0003,
    "current_lrs": [
      0.00029273189266983027,
      0.00029273189266983027,
      0.00029273189266983027
    ],
    "scheduler_base_lrs": [
      0.0003,
      0.0003,
      0.0003
    ],
    "scheduler_last_epoch": 20,
    "ema_updates": 38342,
    "optimizer_state_entries": 439,
    "saved_scaler": {
      "scale": 16.0,
      "growth_factor": 2.0,
      "backoff_factor": 0.5,
      "growth_interval": 2000,
      "_growth_tracker": 744
    },
    "active_scaler": {},
    "scaler_note": "The saved scaler is inactive when recovery AMP is disabled.",
    "loaded_best_fitness": 0.35972,
    "training_batches": 64,
    "validation_batches": 2
  },
  "cuda_at_start": {
    "device": 0,
    "driver_requested": true,
    "driver_queried": true,
    "errors": [],
    "device_index": 0,
    "status": "ok",
    "allocated_bytes": 51516416,
    "allocated_gib": 0.04797840118408203,
    "reserved_bytes": 79691776,
    "reserved_gib": 0.07421875,
    "peak_allocated_bytes": 51516416,
    "peak_allocated_gib": 0.04797840118408203,
    "peak_reserved_bytes": 79691776,
    "peak_reserved_gib": 0.07421875,
    "num_ooms": 0,
    "num_alloc_retries": 0,
    "driver_free_bytes": 11511267328,
    "driver_free_gib": 10.720703125,
    "driver_total_bytes": 12884377600,
    "driver_total_gib": 11.99951171875
  },
  "completed_epoch": 21,
  "completed_epoch_human": 22,
  "actual_training_batches": 64,
  "training_loss": [
    1.2595123052597046,
    1.4112852811813354,
    1.4135695695877075
  ],
  "epoch_validation_metrics": {
    "metrics/precision(B)": 0.96124,
    "metrics/recall(B)": 0.5405,
    "metrics/mAP50(B)": 0.6193,
    "metrics/mAP50-95(B)": 0.43147,
    "val/box_loss": 1.46191,
    "val/cls_loss": 1.32992,
    "val/dfl_loss": 1.46173
  },
  "training_and_epoch_validation_seconds": 22.140617199998815,
  "cuda_after_epoch": {
    "device": 0,
    "driver_requested": false,
    "driver_queried": false,
    "errors": [],
    "device_index": 0,
    "status": "ok",
    "allocated_bytes": 171184128,
    "allocated_gib": 0.15942764282226562,
    "reserved_bytes": 3416260608,
    "reserved_gib": 3.181640625,
    "peak_allocated_bytes": 2713226240,
    "peak_allocated_gib": 2.526888847351074,
    "peak_reserved_bytes": 3416260608,
    "peak_reserved_gib": 3.181640625,
    "num_ooms": 0,
    "num_alloc_retries": 0
  },
  "final_validation_metrics": {
    "metrics/precision(B)": 0.9612931860781632,
    "metrics/recall(B)": 0.5415677743908459,
    "metrics/mAP50(B)": 0.6194064586779076,
    "metrics/mAP50-95(B)": 0.4315516033184087
  },
  "elapsed_seconds": 35.6040745999926,
  "source_checkpoint_unchanged": true,
  "cpu_tests": {
    "passed": 143,
    "seconds": 9.12,
    "expected_tracer_warnings": 1
  },
  "scope": "One 64-batch CUDA diagnostic epoch and 8 validation images; not a 200-epoch stability result.",
  "runtime_audit": {
    "path": "reports/fp32_recovery_validation.json",
    "sha256": "b0782f4f5cea03e0ec39e23b941a0955861fd7c0f4119d990a048423bc128195",
    "bytes": 2363074
  },
  "checkpoint_audits": {
    "epoch21.pt": {
      "source": "E:\\VSLAM_ZHL\\dg_yolo\\runs\\recovery_probe\\fp32_resume_probe\\weights\\epoch21.pt",
      "epoch": 21,
      "completed_epochs": 22,
      "weights_valid": true,
      "resume_valid": true,
      "section_finite": {
        "model": true,
        "ema": true,
        "optimizer": true
      },
      "dtype_counts": {
        "model": {},
        "ema": {
          "torch.float32": 656,
          "torch.int64": 106
        },
        "optimizer": {
          "torch.float32": 1317
        }
      }
    },
    "last.pt": {
      "source": "E:\\VSLAM_ZHL\\dg_yolo\\runs\\recovery_probe\\fp32_resume_probe\\weights\\last.pt",
      "epoch": -1,
      "completed_epochs": null,
      "weights_valid": true,
      "resume_valid": false,
      "section_finite": {
        "model": true,
        "ema": true,
        "optimizer": true
      },
      "dtype_counts": {
        "model": {
          "torch.float32": 656,
          "torch.int64": 106
        },
        "ema": {},
        "optimizer": {}
      }
    },
    "best.pt": {
      "source": "E:\\VSLAM_ZHL\\dg_yolo\\runs\\recovery_probe\\fp32_resume_probe\\weights\\best.pt",
      "epoch": -1,
      "completed_epochs": null,
      "weights_valid": true,
      "resume_valid": false,
      "section_finite": {
        "model": true,
        "ema": true,
        "optimizer": true
      },
      "dtype_counts": {
        "model": {
          "torch.float32": 656,
          "torch.int64": 106
        },
        "ema": {},
        "optimizer": {}
      }
    }
  },
  "recovery_source": {
    "path": "runs/dynamic_yolo/yolo11n_dg_b4/weights/epoch20.pt",
    "completed_epochs": 21,
    "next_epoch": 22,
    "source_bad_weights": [
      "last.pt",
      "best.pt",
      "epoch30.pt",
      "epoch40.pt"
    ],
    "failure_kind": "FP16 BatchNorm running_var buffers contain Inf; sampled parameters and optimizer tensors are finite.",
    "root_cause_limit": "The first NaN loss trigger and the reason for increasing BN variance are not proven.",
    "changes": [
      "FP32 validation and EMA checkpoint storage",
      "FP32 optimizer checkpoint storage",
      "finite preflight and atomic checked saves",
      "AMP disabled",
      "lr0 rebased from 0.001 to 0.0003"
    ],
    "output_name": "yolo11n_dg_b4_recovered_fp32"
  },
  "full_dataset_launch": {
    "launched_at": "2026-10-09T15:18:59.2467338+08:00",
    "timezone": "Asia/Shanghai",
    "conda_process_id": 17808,
    "conda_environment": "yolov11",
    "checkpoint": "E:\\VSLAM_ZHL\\dg_yolo\\runs\\dynamic_yolo\\yolo11n_dg_b4\\weights\\epoch20.pt",
    "checkpoint_backup": "E:\\VSLAM_ZHL\\dg_yolo\\runs\\launches\\fp32-recovery-20261009-151859\\epoch20.pt",
    "checkpoint_sha256": "3DF448B03090AEB15F9846510514EE1955AF1C7C33EFD01988DD5DA21BAF1E13",
    "checkpoint_completed_epochs": 21,
    "resumed_from_epoch": 22,
    "target_epochs": 200,
    "amp": false,
    "lr0": 0.0003,
    "batch": 4,
    "nbs": 16,
    "output_directory": "E:\\VSLAM_ZHL\\dg_yolo\\runs\\dynamic_yolo\\yolo11n_dg_b4_recovered_fp32",
    "stdout": "E:\\VSLAM_ZHL\\dg_yolo\\runs\\launches\\fp32-recovery-20261009-151859\\stdout.log",
    "stderr": "E:\\VSLAM_ZHL\\dg_yolo\\runs\\launches\\fp32-recovery-20261009-151859\\stderr.log",
    "arguments": [
      "run",
      "--no-capture-output",
      "-n",
      "yolov11",
      "python",
      "-X",
      "utf8",
      "train.py",
      "--config",
      "configs/train-stable-fp32.yaml",
      "--resume",
      "E:\\VSLAM_ZHL\\dg_yolo\\runs\\dynamic_yolo\\yolo11n_dg_b4\\weights\\epoch20.pt",
      "--resume-name",
      "yolo11n_dg_b4_recovered_fp32"
    ],
    "status": "started; observed finite losses during epoch 22; 200 epochs not yet complete"
  }
}
````

## reports/validation_summary.json

````json
{
  "date_local": "2026-10-07",
  "timezone": "Asia/Shanghai",
  "status": "passed",
  "environment": {
    "conda": "yolov11",
    "python": "3.10.19",
    "torch": "2.1.2+cu118",
    "torchvision": "0.16.2+cu118",
    "torch_cuda_runtime": "11.8",
    "ultralytics": "8.3.231",
    "gpu": "NVIDIA GeForce RTX 3080 Ti 12 GiB",
    "cuda_reinstalled": false,
    "added_auxiliary_packages": ["pycocotools", "tensorboard", "pytest"]
  },
  "test_suite": {
    "command": "conda run --no-capture-output -n yolov11 python -m pytest tests -q",
    "passed": 41,
    "failed": 0,
    "warning": "Standalone ONNX tracing fixes channel validation as a graph constant; full dynamic spatial/batch exports were separately verified."
  },
  "dataset": {
    "train_images": 25740,
    "val_images": 2860,
    "classes": ["person", "cat", "dog"],
    "missing_labels": 0,
    "invalid_files": 0,
    "duplicate_train_label_rows": 1,
    "source_labels_modified": false,
    "full_image_decode_audit": false,
    "report": "reports/dataset_audit.json"
  },
  "smoke_training": {
    "source": "copies of real Dynamic-SLAM-YOLO images",
    "train_images": 8,
    "val_images": 4,
    "imgsz": 128,
    "batch": 2,
    "epochs": 1,
    "cuda_amp": true,
    "variants_verified": ["full torchvision fallback", "full pure PyTorch fallback", "baseline"],
    "artifacts_verified": ["best.pt", "last.pt", "results.csv", "training.log", "TensorBoard events", "validation plots"],
    "accuracy_benchmark": false,
    "formal_200_epoch_training_started": false
  },
  "evaluation_smoke": {
    "data": "runs/smoke_dataset/data.yaml",
    "detector": "runs/dynamic_yolo/smoke_full/weights/best.pt",
    "interface_baseline": "COCO80 yolo11n.pt mapped by class names",
    "formal_fair_ablation": false,
    "metrics": ["mAP50", "mAP50-95", "Precision", "Recall", "F1", "COCO size AP", "TP/FP/FN", "parameters", "estimated FLOPs", "measured latency/FPS"],
    "plots": ["confusion matrix", "PR curves", "validation predictions"],
    "directory": "runs/smoke_eval/comparison"
  },
  "deployment": {
    "static_onnx": "passed",
    "static_torchscript": "passed",
    "dynamic_onnx": "passed including batch=2, rectangular input and 640x640",
    "onnx_runtime_provider": "CPUExecutionProvider",
    "repconv_fusion": "passed",
    "learned_dcn_offsets_preserved": true,
    "report": "reports/deployment_validation.json",
    "tensorrt_engine": "not tested: TensorRT is not installed",
    "official_internimage_cuda": "not tested: extension is not installed",
    "prediction_jsonl": "passed: 4 frames, original-pixel XYXY boxes and empty-list interface",
    "pseudo_label_stream": "passed: 4 images, twelve-class mapping, explicit unmapped box warning",
    "sam2_training": false
  }
}
````

## scripts/__init__.py

````python
"""Command line dataset and environment tools."""
````

## scripts/audit_checkpoints.py

````python
"""Audit raw saved EMA/model buffers and optimizer values on CPU before resume."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.common import ensure_conda, resolve_path, setup_logging  # noqa: E402
from utils.checkpoints import audit_checkpoints, discover_checkpoints, write_audit_report  # noqa: E402

LOGGER = logging.getLogger("dg_yolo.checkpoint_audit")


def main() -> None:
    ensure_conda()
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run", default="runs/dynamic_yolo/yolo11n_dg_b4", help="Run containing weights/ and optional resume_backups/")
    source.add_argument("--weights", "--weights-list", "--weightslist", dest="weights", nargs="+", help="Explicit trusted local checkpoints")
    parser.add_argument("--max-files", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for bounded tensor reductions")
    parser.add_argument("--output", default="reports/checkpoint_nan_audit.json")
    args = parser.parse_args()
    if args.max_files < 1 or args.threads < 1:
        raise ValueError("--max-files and --threads must be positive.")
    torch.set_num_threads(args.threads)
    if args.weights:
        paths = sorted({resolve_path(path).resolve() for path in args.weights}, key=lambda path: str(path).lower())
        if len(paths) > args.max_files:
            raise ValueError(f"Requested {len(paths)} checkpoints exceeds --max-files={args.max_files}; increase the explicit bound.")
    else:
        paths = discover_checkpoints(resolve_path(args.run), max_files=args.max_files)
    if not paths:
        raise FileNotFoundError("No checkpoints found in the selected run/weights directory.")
    LOGGER.info("Auditing %d raw checkpoint(s), CPU only", len(paths))
    report = audit_checkpoints(paths)
    output = resolve_path(args.output)
    write_audit_report(output, report)
    for item in report["files"]:
        if not item["loaded"]:
            LOGGER.error("%s: %s", item["source"], item["error"])
            continue
        invalid = sum(len(item[name]["invalid_tensors"]) for name in ("model", "ema", "optimizer", "scaler"))
        LOGGER.info("%s: saved epoch=%s (human=%s), invalid tensors=%d, EMA buffers=%d, optimizer finite=%s, resume=%s",
                    Path(item["source"]).name, item["epoch"], item["epoch_human"], invalid,
                    item["ema"]["buffer_tensors"], item["optimizer"]["valid"], item["resume_valid"])
        for section in ("model", "ema", "optimizer", "scaler"):
            bad = [tensor for tensor in item[section]["tensors"] if not tensor["valid"]]
            for tensor in bad[:5]:
                LOGGER.warning("  %s: %s nan=%s +inf=%s -inf=%s finite_abs_max=%s",
                               tensor["name"], tensor["dtype"], tensor.get("nan"), tensor.get("posinf"),
                               tensor.get("neginf"), tensor.get("finite_abs_max"))
    LOGGER.info("Latest safe unstripped resume candidate: %s", report["resume_candidate"])
    LOGGER.info("Full raw tensor audit: %s", output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as error:
        LOGGER.error("Checkpoint audit failed: %s", error)
        raise SystemExit(1) from error
````

## scripts/auto_label.py

````python
"""Generate reviewable YOLO pseudo labels in a separate dataset root.

COCO has no 'box' class. Missing class names are reported, never assigned an
invented COCO ID. Existing labels/images are retained unless --overwrite is set.
"""
from __future__ import annotations

import argparse
import locale
import logging
import sys
from pathlib import Path
from typing import Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.convert_dataset import DatasetWriter, NAME_ALIASES  # noqa: E402
from utils.data import IMAGE_SUFFIXES, normalize_names, save_json  # noqa: E402

LOGGER = logging.getLogger("dg_yolo.auto_label")


def build_class_map(
    source_names: Mapping[int, str] | list[str], target_names: list[str]
) -> tuple[dict[int, int], list[str]]:
    """Map class names rather than IDs, allowing table <- dining table."""
    source = normalize_names(source_names)
    mapping: dict[int, int] = {}
    for source_id, name in enumerate(source):
        target = name if name in target_names else NAME_ALIASES.get(name, name)
        if target in target_names:
            mapping[source_id] = target_names.index(target)
    covered = set(mapping.values())
    missing = [name for index, name in enumerate(target_names) if index not in covered]
    return mapping, missing


def read_target_names(data: str | Path) -> list[str]:
    """Read class metadata independently of whether a future dataset root exists."""
    from utils.common import load_yaml

    raw = load_yaml(data)
    names = normalize_names(raw.get("names"))
    if "nc" in raw and int(raw["nc"]) != len(names):
        raise ValueError("Dataset nc disagrees with the explicit names mapping.")
    return names


def write_image_manifest(images: Sequence[Path], path: Path) -> Path:
    """Use the file loader to decode batches lazily, avoiding a list-backed RAM preload."""
    paths = [str(image.resolve()) for image in images]
    if any("\n" in item or "\r" in item for item in paths):
        raise ValueError("Image filenames containing line breaks cannot be written to a manifest.")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Ultralytics 8.3.231 reads the manifest with Path.read_text()'s default
    # encoding. Match it on Windows, where UTF-8 is not always the locale default.
    path.write_text("\n".join(paths) + "\n", encoding=locale.getpreferredencoding(False))
    return path


def main() -> None:
    from utils.common import ensure_conda, resolve_path, setup_logging

    ensure_conda()
    from models.yolo11n_dg import load_model
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Image root; nested sequence directories are retained")
    parser.add_argument("--output", type=Path, required=True, help="New YOLO dataset root, separate from source")
    parser.add_argument("--split", required=True, choices=("train", "val", "test"), help="Explicit preassigned split")
    parser.add_argument("--data", default="configs/data.yaml", help="YAML defining target class names")
    parser.add_argument("--weights", default="yolo11n.pt", help="COCO or custom detector checkpoint")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace existing output pairs")
    args = parser.parse_args()
    if not (0 < args.conf <= 1 and 0 < args.iou <= 1):
        raise ValueError("Confidence and IoU must be in (0, 1].")
    source = resolve_path(args.source).resolve()
    output = resolve_path(args.output).resolve()
    if source == output or source in output.parents:
        raise ValueError("--output must be separate from --source and cannot be nested inside it.")
    if not source.is_dir():
        raise FileNotFoundError(f"Image source directory not found: {source}")
    images = sorted(path for path in source.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No source images in {source}")
    names = read_target_names(args.data)
    model = load_model(args.weights)
    mapping, missing = build_class_map(model.names, names)
    if missing:
        LOGGER.warning("Teacher cannot pseudo-label these target classes: %s. Annotate them manually.", ", ".join(missing))
    if not mapping:
        raise ValueError("Teacher and target dataset have no matching class names.")
    LOGGER.info("Teacher -> target mapping: %s", {model.names[key]: names[value] for key, value in mapping.items()})
    writer = DatasetWriter(output, names, overwrite=args.overwrite)
    manifest = write_image_manifest(images, output / "source_images.txt")
    # Restrict classes before NMS; output boxes retain source/teacher class IDs.
    predictions = model.predict(
        source=str(manifest), stream=True, conf=args.conf, iou=args.iou,
        imgsz=args.imgsz, device=args.device, batch=args.batch, max_det=args.max_det,
        classes=list(mapping), verbose=False, save=False,
    )
    for index, result in enumerate(predictions, start=1):
        source_image = Path(result.path).resolve()
        boxes: list[tuple[int, tuple[float, ...]]] = []
        if result.boxes is not None:
            xyxy = result.boxes.xyxy.detach().cpu().numpy()
            classes = result.boxes.cls.detach().cpu().numpy().astype(int)
            for category, box in zip(classes, xyxy):
                if int(category) in mapping:
                    boxes.append((mapping[int(category)], tuple(float(value) for value in box)))
        writer.write(source_image, source_image.relative_to(source), args.split, boxes)
        if index % 100 == 0:
            LOGGER.info("Pseudo-labelled %d/%d images", index, len(images))
    destination = writer.finish()
    save_json(output / "pseudo_label_metadata.json", {
        "teacher": args.weights, "source": str(source), "image_manifest": str(manifest),
        "image_manifest_encoding": locale.getpreferredencoding(False),
        "loader": "streaming file manifest; original image decoding occurs per batch",
        "split": args.split, "confidence": args.conf,
        "nms_iou": args.iou, "mapping": {str(key): value for key, value in mapping.items()},
        "unmapped_target_classes": missing, "review_required": True,
        "warning": "Pseudo labels are incomplete teacher predictions, not ground truth. Review before training or evaluation.",
    })
    LOGGER.info("Pseudo labels written to %s. Review labels, especially teacher misses, before use.", destination)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as error:
        LOGGER.error("Pseudo-labelling failed: %s", error)
        raise SystemExit(1) from error
````

## scripts/bundle_project.py

````python
"""Create a reviewable source listing and archive without data or weight binaries."""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".cache", ".ultralytics", "Ultralytics", ".pytest_cache", "__pycache__", "runs", ".git", "pytest_runtime_tmp", "pytest_runtime_tmp_final", "pytest_nan_tmp", "pytest_nan_final"}
SKIP_FILES = {"checkpoint_nan_audit.json", "fp32_recovery_validation.json"}  # Detailed runtime audits stay local.
SOURCE_SUFFIXES = {".py", ".ps1", ".yaml", ".yml", ".txt", ".md", ".json"}


def source_files() -> list[Path]:
    files = []
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in relative.parts):
            continue
        if path.is_file() and (path.suffix in SOURCE_SUFFIXES or path.name == ".gitignore"):
            if path.name not in {"CODE_LISTING.md", "source_manifest.json", *SKIP_FILES}:
                files.append(path)
    order = {"README.md": 0, "requirements.txt": 1, "requirements-extra.txt": 2}
    return sorted(files, key=lambda path: (order.get(path.name, 3), path.relative_to(ROOT).as_posix()))


def main() -> None:
    import hashlib
    import json
    files = source_files()
    lines = ["# 完整工程源码", "", "## 项目文件", "", "```text"]
    lines.extend(path.relative_to(ROOT).as_posix() for path in files)
    lines.extend(["```", "", "以下逐文件给出完整内容，均为可执行文件和实际配置。", ""])
    for path in files:
        suffix = path.suffix.lstrip(".")
        language = {"py": "python", "ps1": "powershell", "yml": "yaml", "txt": "text", "md": "markdown"}.get(suffix, suffix)
        # Four-backtick fences allow README's triple-backtick examples verbatim.
        lines.extend([f"## {path.relative_to(ROOT).as_posix()}", "", f"````{language}",
                      path.read_text(encoding="utf-8").rstrip("\n"), "````", ""])
    lines.extend(["## 训练与评估命令", "", "```powershell", "Set-Location E:\\VSLAM_ZHL\\dg_yolo",
                  "conda activate yolov11", "python -m pytest tests -q", "python train.py --config configs/train-rtx3080ti.yaml --name yolo11n_dg_b4",
                  "# 当前中断任务：从已审计的 epoch20.pt 恢复到新的输出目录。",
                  "python train.py --config configs/train-stable-fp32.yaml --resume runs/dynamic_yolo/yolo11n_dg_b4/weights/epoch20.pt --resume-name yolo11n_dg_b4_recovered_fp32",
                  "# 新任务生成 best.pt 后再评估和导出。",
                  "python val.py --weights runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt --device 0 --batch 4",
                  "python export.py --model runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt --format onnx --dcn-export pytorch --opset 17", "```", ""])
    listing = ROOT / "CODE_LISTING.md"
    listing.write_text("\n".join(lines), encoding="utf-8")
    manifest = {path.relative_to(ROOT).as_posix(): {"bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in files}
    manifest_path = ROOT / "reports" / "source_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    archive = ROOT.parent / "dg_yolo_complete.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for path in [*files, listing, manifest_path]:
            output.write(path, "dg_yolo/" + path.relative_to(ROOT).as_posix())
    print(f"{len(files)} source/report files; listing={listing}; archive={archive}")


if __name__ == "__main__":
    main()
````

## scripts/check_environment.py

````python
"""Record existing Conda/PyTorch/CUDA configuration without installing anything."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def command_output(command: list[str]) -> dict[str, Any]:
    """Run a read-only version query and keep both output and failures."""
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
        return {
            "command": command,
            "returncode": process.returncode,
            "stdout": process.stdout.strip(),
            "stderr": process.stderr.strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": command, "error": f"{type(exc).__name__}: {exc}"}


def package_report(name: str) -> dict[str, Any]:
    try:
        distribution = importlib.metadata.distribution(name)
        return {"version": distribution.version, "location": str(distribution.locate_file(""))}
    except importlib.metadata.PackageNotFoundError:
        return {"installed": False}


def collect_environment(probe_gpu: bool = False) -> dict[str, Any]:
    report: dict[str, Any] = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "prefix": sys.prefix,
            "conda_prefix_env": os.environ.get("CONDA_PREFIX"),
            "conda_environment": (Path(sys.prefix) / "conda-meta").is_dir(),
        },
        "platform": platform.platform(),
        "packages": {
            name: package_report(name)
            for name in (
                "torch", "torchvision", "ultralytics", "numpy", "opencv-python",
                "onnx", "onnxruntime", "onnxruntime-gpu", "onnxslim", "tensorboard",
                "pycocotools", "tensorrt", "pytest", "DCNv3",
            )
        },
        "policy": "Preserve installed Python, torch, torchvision and CUDA; do not reinstall CUDA.",
    }
    try:
        import torch

        torch_report: dict[str, Any] = {
            "version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count(),
            "compiled_cuda_arches": torch.cuda.get_arch_list() if torch.cuda.is_available() else [],
            "gpus": [],
        }
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            torch_report["gpus"].append({
                "index": index,
                "name": properties.name,
                "memory_GiB": round(properties.total_memory / 1024**3, 3),
                "compute_capability": f"{properties.major}.{properties.minor}",
            })
        if probe_gpu and torch.cuda.is_available():
            # Validate real CUDA execution, not only driver enumeration.
            value = torch.ones((32, 32), device="cuda")
            result = value @ value
            torch.cuda.synchronize()
            torch_report["gpu_matmul_ok"] = float(result[0, 0].item()) == 32.0
        report["torch"] = torch_report
        try:
            import torchvision
            from torchvision.ops import deform_conv2d, nms

            boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], dtype=torch.float32)
            nms(boxes, torch.ones(1), 0.5)
            sample = torch.ones((1, 2, 5, 5), dtype=torch.float32)
            offsets = torch.zeros((1, 18, 5, 5), dtype=torch.float32)
            weights = torch.ones((2, 1, 3, 3), dtype=torch.float32)
            mask = torch.full((1, 9, 5, 5), 1.0 / 9, dtype=torch.float32)
            sample.requires_grad_(True)
            output = deform_conv2d(sample, offsets, weights, padding=(1, 1), mask=mask)
            output.mean().backward()
            report["torchvision"] = {
                "version": torchvision.__version__,
                "nms_cpu_ok": True,
                "deform_conv2d_cpu_forward_backward_ok": bool(torch.isfinite(sample.grad).all()),
            }
            if probe_gpu and torch.cuda.is_available():
                gpu_sample = torch.ones((1, 2, 5, 5), device="cuda", requires_grad=True)
                deform_conv2d(
                    gpu_sample, offsets.cuda(), weights.cuda(), padding=(1, 1), mask=mask.cuda()
                ).mean().backward()
                torch.cuda.synchronize()
                report["torchvision"]["deform_conv2d_cuda_forward_backward_ok"] = bool(
                    torch.isfinite(gpu_sample.grad).all()
                )
        except Exception as exc:
            report["torchvision"] = {"error": f"{type(exc).__name__}: {exc}"}
    except Exception as exc:
        report["torch"] = {"error": f"{type(exc).__name__}: {exc}"}
    # Driver's maximum supported CUDA is not the PyTorch runtime or nvcc toolkit.
    for program, arguments in {
        "nvidia-smi": ["--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        "nvcc": ["--version"],
    }.items():
        executable = shutil.which(program)
        if not executable and program == "nvidia-smi":
            candidate = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
            executable = str(candidate) if candidate.exists() else None
        report[program] = command_output([executable, *arguments]) if executable else {"found": False}
        if executable and program == "nvidia-smi":
            report["nvidia-smi"]["full_driver_report"] = command_output([executable])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(PROJECT_ROOT / "reports" / "environment.json"))
    parser.add_argument("--probe-gpu", action="store_true", help="Also run small CUDA matmul and torchvision backward probes.")
    parser.add_argument("--constraints", default=None, help="Write exact installed torch/torchvision pip constraints.")
    args = parser.parse_args()
    report = collect_environment(args.probe_gpu)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Environment report saved: {output}", file=sys.stderr)
    if not report["python"]["conda_environment"]:
        raise SystemExit("Use an existing Conda-managed Python interpreter.")
    if "error" in report.get("torch", {}):
        raise SystemExit("PyTorch import failed; see the environment report.")
    if args.constraints:
        constraints = Path(args.constraints).resolve()
        constraints.parent.mkdir(parents=True, exist_ok=True)
        locked = []
        for name in ("torch", "torchvision", "torchaudio", "numpy", "opencv-python"):
            try:
                locked.append(f"{name}=={importlib.metadata.version(name)}")
            except importlib.metadata.PackageNotFoundError:
                continue
        constraints.write_text("\n".join(locked) + "\n", encoding="utf-8")
        print(f"Existing CUDA wheel constraints saved: {constraints}", file=sys.stderr)


if __name__ == "__main__":
    main()
````

## scripts/convert_dataset.py

````python
"""Convert explicit COCO/VOC/mask dataset splits to YOLO detection labels.

Video sequences must be assigned as a unit with --split-manifest. This script
never randomly partitions adjacent frames or changes the source dataset.
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.data import (  # noqa: E402
    IMAGE_SUFFIXES, audit_dataset, clipped_xyxy_to_yolo, normalize_names, save_json,
)

LOGGER = logging.getLogger("dg_yolo.convert")
NAME_ALIASES = {"dining table": "table", "motorbike": "motorcycle"}


def read_mapping(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8-sig") as stream:
        value = json.load(stream) if path.suffix.lower() == ".json" else yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return {str(key): item for key, item in value.items()}


def sequence_split_map(manifest: Mapping[str, Any]) -> dict[str, str]:
    """Validate {train: [sequence names], val: [...], test: [...]} without leakage."""
    result: dict[str, str] = {}
    for split, sequences in manifest.items():
        if split not in {"train", "val", "test"} or not isinstance(sequences, list):
            raise ValueError("Split manifest must be {train: [...], val: [...], test: [...]}.")
        for sequence in sequences:
            sequence = str(sequence).replace("\\", "/").strip("/")
            if sequence in result:
                raise ValueError(f"Sequence {sequence!r} assigned more than once ({result[sequence]}, {split}).")
            result[sequence] = split
    if not result:
        raise ValueError("Split manifest cannot be empty.")
    return result


def infer_sequence(relative: Path, depth: int, declared: Any = None) -> str:
    if declared is not None:
        return str(declared)
    parts = relative.parent.parts
    return "/".join(parts[:depth]) if parts else "."


def category_target(source_name: str, names: list[str], aliases: Mapping[str, Any]) -> int | None:
    mapped = aliases.get(source_name, source_name if source_name in names else NAME_ALIASES.get(source_name, source_name))
    if isinstance(mapped, int):
        if not 0 <= mapped < len(names):
            raise ValueError(f"Invalid target class ID {mapped} for {source_name}")
        return mapped
    return names.index(str(mapped)) if str(mapped) in names else None


def safe_relative(path: str | Path) -> Path:
    value = Path(path)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError(f"Image filename must stay inside image root: {path}")
    return value


class DatasetWriter:
    """Write new image/label pairs while rejecting collisions and existing-file overwrites."""

    def __init__(self, output: Path, names: list[str], *, overwrite: bool, min_size: float = 1.0) -> None:
        self.output = output.resolve()
        self.names = names
        self.overwrite = overwrite
        self.min_size = min_size
        self.counts: Counter[str] = Counter()
        self.claimed: set[tuple[str, str]] = set()
        data_yaml = self.output / "data.yaml"
        if data_yaml.exists():
            existing = read_mapping(data_yaml)
            if normalize_names(existing.get("names")) != names:
                raise ValueError(f"Existing {data_yaml} has a different class ordering.")

    def write(self, source: Path, relative: Path, split: str, boxes: list[tuple[int, tuple[float, ...]]]) -> None:
        if not source.is_file():
            raise FileNotFoundError(f"Missing source image: {source}")
        relative = safe_relative(relative)
        key = (split, relative.with_suffix(".txt").as_posix().lower())
        if key in self.claimed:
            raise ValueError(f"Two source images produce the same label: {key}")
        self.claimed.add(key)
        image_out = self.output / "images" / split / relative
        label_out = self.output / "labels" / split / relative.with_suffix(".txt")
        if (image_out.exists() or label_out.exists()) and not self.overwrite:
            LOGGER.warning("Skipping existing destination pair: %s (use --overwrite explicitly)", label_out)
            self.counts["skipped_existing"] += 1
            return
        with Image.open(source) as image:
            width, height = image.size
            if image.getexif().get(274, 1) != 1:
                raise ValueError(f"{source}: EXIF rotation must be baked into pixels and annotations before conversion.")
        lines: list[str] = []
        for category, box in boxes:
            normalized = clipped_xyxy_to_yolo(box, width, height, min_size=self.min_size)
            if normalized is None:
                self.counts["skipped_degenerate_boxes"] += 1
                continue
            lines.append(f"{category} " + " ".join(f"{value:.8f}" for value in normalized))
            self.counts[f"instances/{self.names[category]}"] += 1
        image_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != image_out.resolve():
            shutil.copy2(source, image_out)
        label_out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        self.counts[f"images/{split}"] += 1
        if not lines:
            self.counts["negative_images"] += 1

    def finish(self) -> Path:
        self.output.mkdir(parents=True, exist_ok=True)
        data = {"path": self.output.as_posix(), "names": dict(enumerate(self.names))}
        for split in ("train", "val", "test"):
            if (self.output / "images" / split).exists():
                data[split] = f"images/{split}"
        destination = self.output / "data.yaml"
        destination.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        save_json(self.output / "conversion_report.json", dict(self.counts))
        return destination


def choose_split(relative: Path, args: argparse.Namespace, declared_sequence: Any = None) -> str:
    if args.sequence_splits is None:
        return args.split
    sequence = infer_sequence(relative, args.sequence_depth, declared_sequence)
    if sequence not in args.sequence_splits:
        raise ValueError(f"Sequence {sequence!r} missing from --split-manifest; image={relative}")
    return args.sequence_splits[sequence]


def convert_coco(args: argparse.Namespace, writer: DatasetWriter) -> None:
    with args.annotations.open("r", encoding="utf-8") as stream:
        source = json.load(stream)
    categories: dict[int, int] = {}
    for category in source["categories"]:
        target = category_target(str(category["name"]), writer.names, args.aliases)
        if target is not None:
            categories[int(category["id"])] = target
        else:
            LOGGER.info("Ignoring source category outside target names: %s", category["name"])
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in source.get("annotations", []):
        grouped[int(annotation["image_id"])].append(annotation)
    video_names = {int(item["id"]): str(item.get("name", item["id"])) for item in source.get("videos", [])}
    for image in source["images"]:
        relative = safe_relative(image["file_name"])
        boxes: list[tuple[int, tuple[float, ...]]] = []
        for annotation in grouped.get(int(image["id"]), []):
            if int(annotation["category_id"]) not in categories:
                continue
            # YOLO txt has no crowd/ignore region field. Such annotations need separate ignore-aware training.
            if (annotation.get("iscrowd", 0) or annotation.get("ignore", 0)) and not args.include_crowd:
                writer.counts["skipped_crowd_or_ignore"] += 1
                continue
            x, y, width, height = [float(value) for value in annotation["bbox"]]
            boxes.append((categories[int(annotation["category_id"])], (x, y, x + width, y + height)))
        sequence = image.get("sequence", image.get("sequence_id"))
        if sequence is None and "video_id" in image:
            sequence = video_names.get(int(image["video_id"]), str(image["video_id"]))
        with Image.open(args.images / relative) as actual_image:
            actual_size = actual_image.size
        expected_size = (int(image["width"]), int(image["height"]))
        if actual_size != expected_size:
            raise ValueError(f"COCO dimensions {expected_size} disagree with image {relative}: {actual_size}")
        writer.write(args.images / relative, relative, choose_split(relative, args, sequence), boxes)
    if writer.counts["skipped_crowd_or_ignore"]:
        LOGGER.warning("Skipped crowd/ignore boxes: YOLO txt cannot encode ignore regions. Review crowded scenes manually.")


def convert_voc(args: argparse.Namespace, writer: DatasetWriter) -> None:
    for annotation in sorted(args.annotations.rglob("*.xml")):
        tree = ET.parse(annotation).getroot()
        filename = tree.findtext("filename")
        if not filename:
            raise ValueError(f"Missing VOC filename: {annotation}")
        folder = annotation.relative_to(args.annotations).parent
        candidate = folder / safe_relative(filename)
        relative = candidate if (args.images / candidate).is_file() else safe_relative(filename)
        boxes: list[tuple[int, tuple[float, ...]]] = []
        for obj in tree.findall("object"):
            target = category_target(str(obj.findtext("name")), writer.names, args.aliases)
            if target is None:
                continue
            if obj.findtext("difficult", "0") == "1" and not args.include_difficult:
                writer.counts["skipped_difficult"] += 1
                continue
            bbox = obj.find("bndbox")
            if bbox is None:
                raise ValueError(f"Missing bndbox in {annotation}")
            # VOC convention is one-based inclusive; internal xyxy is zero-based half-open.
            xmin = float(bbox.findtext("xmin", "nan")) - 1.0
            ymin = float(bbox.findtext("ymin", "nan")) - 1.0
            xmax = float(bbox.findtext("xmax", "nan"))
            ymax = float(bbox.findtext("ymax", "nan"))
            boxes.append((target, (xmin, ymin, xmax, ymax)))
        writer.write(args.images / relative, relative, choose_split(relative, args), boxes)


def masks_to_boxes(mask: np.ndarray, class_map: Mapping[int, int], *, mode: str = "semantic") -> list[tuple[int, tuple[float, ...]]]:
    """Extract each connected semantic component or each explicitly mapped instance ID.

    A single semantic mask cannot distinguish touching instances of the same class.
    For an instance-ID mask, provide one class-map entry per instance ID.
    """
    if mask.ndim != 2:
        raise ValueError("Masks must be integer HxW IDs; RGB colors require an explicit color-to-ID conversion.")
    result: list[tuple[int, tuple[float, ...]]] = []
    for pixel_id, class_id in class_map.items():
        binary = (mask == pixel_id).astype(np.uint8)
        if not binary.any():
            continue
        if mode == "instance":
            yy, xx = np.nonzero(binary)
            result.append((class_id, (float(xx.min()), float(yy.min()), float(xx.max() + 1), float(yy.max() + 1))))
        else:
            try:
                import cv2
            except ImportError as error:
                raise RuntimeError("Semantic connected components require opencv-python.") from error
            count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            for index in range(1, count):
                x, y, width, height, _ = stats[index]
                result.append((class_id, (float(x), float(y), float(x + width), float(y + height))))
    return result


def convert_masks(args: argparse.Namespace, writer: DatasetWriter) -> None:
    if not args.class_map:
        raise ValueError("Mask conversion requires --class-map JSON/YAML: {mask_id: target_class_name}.")
    raw_map = read_mapping(args.class_map)
    class_map: dict[int, int] = {}
    for pixel, name in raw_map.items():
        target = category_target(str(name), writer.names, args.aliases) if not isinstance(name, int) else name
        if target is None or not 0 <= target < len(writer.names):
            raise ValueError(f"Unknown target class in mask mapping: {name}")
        class_map[int(pixel)] = target
    for image in sorted(args.images.rglob("*")):
        if image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative = image.relative_to(args.images)
        mask_path = args.annotations / relative.with_suffix(args.mask_suffix)
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing mask for {image}: {mask_path}; unlabeled images are not negatives.")
        with Image.open(mask_path) as opened:
            mask = np.asarray(opened)
        with Image.open(image) as opened:
            expected_size = opened.size
        if mask.shape[:2] != (expected_size[1], expected_size[0]):
            raise ValueError(f"Mask/image shape mismatch: {mask_path}")
        writer.write(image, relative, choose_split(relative, args), masks_to_boxes(mask, class_map, mode=args.mask_mode))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("coco", "voc", "masks", "verify"), required=True)
    parser.add_argument("--images", type=Path, help="Source image root; sequence folders are preserved")
    parser.add_argument("--annotations", type=Path, help="COCO JSON, VOC XML directory, or mask directory")
    parser.add_argument("--output", type=Path, help="New YOLO dataset root")
    parser.add_argument("--data", type=Path, help="Existing YOLO dataset YAML for --format verify")
    parser.add_argument("--names", nargs="+", help="Exact target names and ordering; e.g. person cat dog")
    splitting = parser.add_mutually_exclusive_group()
    splitting.add_argument("--split", choices=("train", "val", "test"), help="Explicit source split; never random")
    splitting.add_argument("--split-manifest", type=Path, help="YAML/JSON {train: [seqA], val: [seqB]}")
    parser.add_argument("--sequence-depth", type=int, default=1, help="Leading directory levels used as sequence ID")
    parser.add_argument("--aliases", type=Path, help="JSON/YAML source-category -> target name or ID")
    parser.add_argument("--class-map", type=Path, help="Mask pixel ID -> target class name or ID")
    parser.add_argument("--mask-mode", choices=("semantic", "instance"), default="semantic")
    parser.add_argument("--mask-suffix", default=".png")
    parser.add_argument("--min-size", type=float, default=1.0, help="Minimum clipped box side in original pixels")
    parser.add_argument("--include-crowd", action="store_true")
    parser.add_argument("--include-difficult", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check-images", action="store_true", help="Decode/verify every image during dataset audit")
    parser.add_argument("--report", type=Path, help="Audit JSON output")
    return parser


def assert_valid_audit(report: Mapping[str, Any]) -> None:
    """Unlabeled images must not silently pass as annotated negative examples."""
    problems = any(
        split["invalid_files"] or split["missing_labels"] for split in report["splits"].values()
    )
    if problems or any(report["same_path_split_overlap"].values()):
        raise ValueError("Dataset audit failed: invalid labels/images, missing labels, or cross-split path overlap.")


def main() -> None:
    from utils.common import ensure_conda, setup_logging

    ensure_conda()
    setup_logging()
    args = build_parser().parse_args()
    if args.format == "verify":
        if not args.data:
            raise ValueError("--format verify requires --data.")
        from utils.common import resolve_data_config

        report = audit_dataset(resolve_data_config(args.data), check_images=args.check_images)
        if args.report:
            save_json(args.report, report)
        LOGGER.info("Dataset audit:\n%s", json.dumps(report, indent=2, ensure_ascii=False))
        assert_valid_audit(report)
        return
    if not all((args.images, args.annotations, args.output, args.names)):
        raise ValueError("Conversion requires --images, --annotations, --output, --names.")
    if not args.split and not args.split_manifest:
        raise ValueError("Assign --split explicitly or use --split-manifest to keep sequences disjoint.")
    if args.sequence_depth < 1 or args.min_size <= 0:
        raise ValueError("--sequence-depth and --min-size must be positive.")
    args.images, args.annotations = args.images.resolve(), args.annotations.resolve()
    args.aliases = read_mapping(args.aliases) if args.aliases else {}
    args.sequence_splits = sequence_split_map(read_mapping(args.split_manifest)) if args.split_manifest else None
    writer = DatasetWriter(args.output, normalize_names(args.names), overwrite=args.overwrite, min_size=args.min_size)
    {"coco": convert_coco, "voc": convert_voc, "masks": convert_masks}[args.format](args, writer)
    data_yaml = writer.finish()
    LOGGER.info("Converted dataset: %s\n%s", data_yaml, json.dumps(dict(writer.counts), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as error:
        LOGGER.error("Conversion failed: %s", error)
        raise SystemExit(1) from error
````

## scripts/run_ablations.ps1

````powershell
<# Train the six architecture variants sequentially using an existing Conda env. #>
[CmdletBinding()]
param(
    [string]$CondaExe = 'D:\Anaconda3\Scripts\conda.exe',
    [string]$Environment = 'yolov11',
    [string]$Config = 'configs/train-rtx3080ti.yaml',
    [string]$Data = 'configs/data.yaml',
    [int]$Epochs = 200,
    [int]$Batch = 4,
    [int]$Accumulate = 4,
    [int]$Seed = 0,
    [string]$Device = '0'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
Push-Location -LiteralPath $projectRoot
try {
    foreach ($variant in @('baseline', 'repconv', 'dcnv3', 'dyhead', 'p2', 'full')) {
        & $CondaExe run --no-capture-output -n $Environment python train.py --config $Config --data $Data --epochs $Epochs --batch $Batch --accumulate $Accumulate --seed $Seed --device $Device --ablation $variant --name "yolo11n_$variant"
        if ($LASTEXITCODE -ne 0) { throw "Ablation failed: $variant" }
    }
} finally {
    Pop-Location
}
````

## scripts/setup_conda.ps1

````powershell
<#
.SYNOPSIS
Inspect an existing Conda environment, optionally install non-CUDA requirements.
.DESCRIPTION
Never creates a new Python environment or chooses/reinstalls CUDA or torch.
Pinned constraints protect installed torch/torchvision and their CUDA wheels.
#>
[CmdletBinding()]
param(
    [string]$EnvPrefix = (Join-Path $env:USERPROFILE '.conda\envs\yolov11'),
    [string]$CondaExe = '',
    [switch]$Install
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$resolvedPrefix = (Resolve-Path -LiteralPath $EnvPrefix).Path
if (-not (Test-Path -LiteralPath (Join-Path $resolvedPrefix 'conda-meta'))) {
    throw "Not a Conda environment: $resolvedPrefix"
}
if (-not (Test-Path -LiteralPath (Join-Path $resolvedPrefix 'python.exe'))) {
    throw "Missing Python in Conda prefix: $resolvedPrefix"
}
if (-not $CondaExe) {
    if ($env:CONDA_EXE -and (Test-Path -LiteralPath $env:CONDA_EXE)) { $CondaExe = $env:CONDA_EXE }
    $condaCommand = Get-Command conda -ErrorAction SilentlyContinue
    if (-not $CondaExe -and $condaCommand) { $CondaExe = $condaCommand.Source }
    if (-not $CondaExe) {
        $candidates = @(
            (Join-Path $env:USERPROFILE 'miniconda3\Scripts\conda.exe'),
            (Join-Path $env:USERPROFILE 'anaconda3\Scripts\conda.exe'),
            'C:\ProgramData\miniconda3\Scripts\conda.exe',
            'C:\ProgramData\anaconda3\Scripts\conda.exe',
            'D:\Anaconda3\Scripts\conda.exe'
        )
        foreach ($candidate in $candidates) {
            if (Test-Path -LiteralPath $candidate) { $CondaExe = $candidate; break }
        }
    }
}
if (-not $CondaExe) { throw 'Conda executable not found. Pass -CondaExe with the existing conda.exe path.' }
Write-Host "Using existing Conda environment: $resolvedPrefix"
& $CondaExe run --no-capture-output -p $resolvedPrefix python (Join-Path $PSScriptRoot 'check_environment.py') --probe-gpu
if ($LASTEXITCODE -ne 0) { throw 'Environment probe failed. Resolve the existing installation before installing project dependencies.' }
if ($Install) {
    $constraintsPath = Join-Path $projectRoot 'reports\installed_torch_constraints.txt'
    & $CondaExe run --no-capture-output -p $resolvedPrefix python (Join-Path $PSScriptRoot 'check_environment.py') --constraints $constraintsPath
    if ($LASTEXITCODE -ne 0) { throw 'Could not lock existing torch/torchvision versions.' }
    # Install the pinned framework without resolving/replacing the CV/CUDA stack.
    & $CondaExe run --no-capture-output -p $resolvedPrefix python -m pip install --no-deps ultralytics==8.3.231
    if ($LASTEXITCODE -ne 0) { throw 'Pinned Ultralytics installation failed.' }
    # Supplementary packages do not depend on torch/torchvision/OpenCV.
    & $CondaExe run --no-capture-output -p $resolvedPrefix python -m pip install -r (Join-Path $projectRoot 'requirements-extra.txt') --constraint $constraintsPath
    if ($LASTEXITCODE -ne 0) { throw 'Project dependency installation failed; no CUDA changes were requested.' }
    & $CondaExe run --no-capture-output -p $resolvedPrefix python (Join-Path $PSScriptRoot 'check_environment.py') --probe-gpu
    if ($LASTEXITCODE -ne 0) { throw 'Post-install environment probe failed.' }
}
Write-Host 'Existing Python / torch / torchvision / CUDA versions have been preserved.'
````

## scripts/smoke_test.py

````python
"""Prepare a tiny COPY of real Dynamic-SLAM-YOLO images for an integration run.

This is a functionality check, not an accuracy benchmark or training split.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.common import ROOT, ensure_conda, load_yaml, resolve_data_config, resolve_path
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--train-images", type=int, default=8)
    parser.add_argument("--val-images", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output", default="runs/smoke_dataset", help="Directory for the small dataset COPY")
    args = parser.parse_args()
    ensure_conda()
    config = load_yaml(resolve_data_config(args.data))
    source = Path(config["path"])
    dest = resolve_path(args.output)
    for split, count in (("train", args.train_images), ("val", args.val_images)):
        if count < 1:
            raise ValueError("Sample counts must be positive")
        images = sorted((source / config[split]).glob("*.jpg"))[:count]
        if len(images) < count:
            raise RuntimeError(f"Not enough images in {split}")
        (dest / "images" / split).mkdir(parents=True, exist_ok=True)
        (dest / "labels" / split).mkdir(parents=True, exist_ok=True)
        for image in images:
            shutil.copy2(image, dest / "images" / split / image.name)
            label = source / "labels" / split / f"{image.stem}.txt"
            if not label.is_file():
                raise FileNotFoundError(label)
            shutil.copy2(label, dest / "labels" / split / label.name)
    config["path"] = dest.as_posix()
    config["train"], config["val"] = "images/train", "images/val"
    data_path = dest / "data.yaml"
    data_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(data_path)
    if not args.prepare_only:
        command = [sys.executable, str(ROOT / "train.py"), "--data", str(data_path),
                   "--epochs", "1", "--batch", "2", "--accumulate", "1", "--imgsz", "128",
                   "--workers", "0", "--name", "smoke_full", "--set", "warmup_epochs=0",
                   "--set", "close_mosaic=0", "--set", "exist_ok=true"]
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
````

## scripts/verify_exports.py

````python
"""Numerically verify complete detector exports, including dynamic ONNX shapes."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.common import ensure_conda, resolve_path, write_json
from models.yolo11n_dg import load_model
from models.repconv import RepConv
from models.dcnv3 import DCNv3
from export import configure_export

import numpy as np
import torch
from ultralytics.nn.modules.head import Detect


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/deployment_verified/detector_static.pt")
    parser.add_argument("--onnx", default="runs/deployment_verified/detector_static.onnx")
    parser.add_argument("--dynamic-onnx", default="runs/deployment_verified/detector_dynamic.onnx")
    parser.add_argument("--torchscript", default="runs/deployment_verified/detector_static.torchscript")
    parser.add_argument("--imgsz", type=int, default=128)
    parser.add_argument("--report", default="reports/deployment_validation.json")
    args = parser.parse_args()
    ensure_conda()
    import onnx
    import onnxruntime as ort
    torch.set_num_threads(2)
    torch.manual_seed(42)
    reference = load_model(args.checkpoint).model.float().cpu().eval()
    dcn_count = configure_export(reference, "pytorch", "onnx", 17)
    reference.fuse(verbose=False)
    for module in reference.modules():
        if isinstance(module, Detect):
            module.export, module.format, module.dynamic = True, "onnx", True
    assert all(module.deploy for module in reference.modules() if isinstance(module, RepConv))
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 2, 1

    def session(path: str) -> ort.InferenceSession:
        target = resolve_path(path)
        onnx.checker.check_model(str(target))
        return ort.InferenceSession(str(target), sess_options=options, providers=["CPUExecutionProvider"])

    static, dynamic = session(args.onnx), session(args.dynamic_onnx)
    scripted = torch.jit.load(str(resolve_path(args.torchscript)), map_location="cpu").eval()
    tests: list[dict] = []

    def compare(label: str, shape: tuple[int, ...], evaluator: object) -> None:
        sample = torch.rand(*shape)
        with torch.inference_mode():
            expected = reference(sample).numpy()
            if isinstance(evaluator, ort.InferenceSession):
                actual = evaluator.run(None, {evaluator.get_inputs()[0].name: sample.numpy()})[0]
            else:
                actual = evaluator(sample).numpy()
        if actual.shape != expected.shape:
            raise AssertionError(f"{label}: output shape mismatch {actual.shape} != {expected.shape}")
        np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=2e-4)
        tests.append({"format": label, "input_shape": list(shape), "output_shape": list(actual.shape),
                      "max_absolute_error": float(np.abs(actual - expected).max()), "passed": True})

    compare("onnx_static", (1, 3, args.imgsz, args.imgsz), static)
    compare("torchscript_static", (1, 3, args.imgsz, args.imgsz), scripted)
    for shape in ((1, 3, 96, 160), (2, 3, 128, 160), (1, 3, 192, 256), (1, 3, 640, 640)):
        compare("onnx_dynamic", shape, dynamic)
    details = {
        "status": "passed", "tests": tests, "dcn_count": dcn_count, "dcn_backend": "pytorch",
        "learned_offsets_preserved": True, "repconv_fused": True,
        "torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
        "provider": "CPUExecutionProvider", "tensorrt": "not_installed_not_tested",
        "checkpoint": str(resolve_path(args.checkpoint)),
        "tolerance": {"absolute": 3e-4, "relative": 2e-4},
    }
    write_json(args.report, details)
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
````

## scripts/verify_fp32_recovery.py

````python
"""Bounded real-CUDA resume probe: one epoch, FP32 validation/save/best reload.

This diagnostic changes only a copied checkpoint's dataset/output metadata.
The 200-epoch schedule, saved epoch and optimizer/EMA state are retained. Its
best-selection threshold is deliberately reset after restoration is verified.
The source checkpoint and the full training run are never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train  # noqa: E402
from models.yolo11n_dg import register_modules  # noqa: E402
from utils.checkpoints import audit_checkpoint, audit_raw_checkpoint, write_audit_report  # noqa: E402
from utils.common import ROOT, ensure_conda, resolve_path  # noqa: E402
from utils.cuda_diagnostics import cuda_memory_snapshot  # noqa: E402


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _checksum(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(handle.read()).hexdigest()


def _fp32_weights(audit: dict[str, Any], section: str) -> None:
    _require(audit["weights_valid"], f"Non-finite weights in {audit['source']}")
    for tensor in audit[section]["tensors"]:
        if tensor["dtype"].startswith(("torch.float", "torch.bfloat")):
            _require(tensor["dtype"] == "torch.float32", f"Unexpected stored dtype: {tensor['name']} {tensor['dtype']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/dynamic_yolo/yolo11n_dg_b4/weights/epoch20.pt")
    parser.add_argument("--data", default="runs/smoke_dataset_640_256/data.yaml")
    parser.add_argument("--output-name", default="fp32_resume_probe")
    parser.add_argument("--prepared", default=".cache/recovery_probe.pt", help="New copied fixture checkpoint; must not exist")
    args = parser.parse_args()
    ensure_conda()
    _require(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.output_name)), "Use a simple unique output name")
    source, dataset, prepared = (resolve_path(path).resolve() for path in (args.checkpoint, args.data, args.prepared))
    output = ROOT / "runs" / "recovery_probe" / args.output_name
    _require(dataset.is_file(), f"Probe dataset YAML is missing: {dataset}")
    _require(not output.exists(), f"Probe directory already exists; choose --output-name: {output}")
    _require(prepared != source and not prepared.exists(), "Choose a new --prepared path; existing checkpoints are preserved")
    register_modules()
    torch.set_num_threads(2)
    source_checksum = _checksum(source)
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    source_audit = audit_raw_checkpoint(checkpoint, source=source)
    _require(source_audit["resume_valid"], "Source raw checkpoint is not a finite resumable checkpoint")
    original_args = checkpoint["train_args"]
    _require(original_args["epochs"] == 200 and original_args["cos_lr"], "Probe requires the existing 200-epoch cosine schedule")
    source_epoch, start_epoch = int(checkpoint["epoch"]), int(checkpoint["epoch"]) + 1
    checkpoint["train_args"] = dict(original_args, data=str(dataset), workers=0,
        project=str(output.parent), name=args.output_name, save_dir=str(output), save_period=1)
    prepared.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents overwriting either the original or a prior fixture.
    with prepared.open("xb") as handle:
        torch.save(checkpoint, handle)
    report: dict[str, Any] = {
        "status": "running", "source_checkpoint": str(source), "source_sha256": source_checksum,
        "prepared_checkpoint": str(prepared), "output_directory": str(output),
        "source_epoch": source_epoch, "source_completed_epochs": start_epoch, "schedule_epochs": 200,
        "fixture_selection_note": "Loaded best_fitness is recorded before setting it to -1 solely to guarantee probe best.pt selection.",
        "validation_passes": [],
    }
    original_logging, original_argv = train.attach_logging, sys.argv
    model_reference: list[Any] = []
    phase_start: list[float] = []

    def logging_wrapper(model: Any, tensorboard: bool, manifest: dict[str, Any]) -> Any:
        cleanup = original_logging(model, tensorboard, manifest)
        model_reference.append(model)

        def restored(trainer: Any) -> None:
            _require(trainer.device.type == "cuda", "This probe requires actual CUDA execution in the existing environment")
            _require(trainer.start_epoch == start_epoch and trainer.epochs == 200, "Saved epoch/schedule was not restored")
            _require(not bool(trainer.amp) and not trainer.args.amp, "FP32 recovery AMP override was not applied")
            _require(trainer.batch_size == 4 and trainer.args.nbs == 16 and trainer.args.workers == 0, "Recovery batch/nbs/workers mismatch")
            _require(0 < len(trainer.train_loader) <= 64 and 0 < len(trainer.test_loader) <= 16,
                     "Probe data must fit at most 64 training and 16 validation batches")
            _require(math.isclose(trainer.args.lr0, .0003), "Recovery base LR override was not applied")
            _require(trainer.ema.updates == checkpoint["updates"], "EMA update counter was not restored")
            for name, tensor in trainer.ema.ema.state_dict().items():
                expected = checkpoint["ema"].state_dict()[name]
                _require(torch.equal(tensor.detach().cpu(), expected.to(dtype=tensor.dtype)), f"EMA restoration mismatch: {name}")
            restored_state = trainer.optimizer.state_dict()["state"]
            for index, expected_state in checkpoint["optimizer"]["state"].items():
                _require(index in restored_state, f"Missing restored optimizer state {index}")
                for name, expected in expected_state.items():
                    if isinstance(expected, torch.Tensor):
                        actual = restored_state[index][name].detach().cpu()
                        _require(bool(torch.isfinite(actual).all()) and torch.equal(actual, expected.to(dtype=actual.dtype)), f"Optimizer restoration mismatch: {index}.{name}")
            _require(all(math.isclose(lr, .0003) for lr in trainer.scheduler.base_lrs), "Cosine base learning rates were not rebased")
            report["restored"] = {"start_epoch": trainer.start_epoch, "next_epoch_human": trainer.start_epoch + 1,
                "epochs": trainer.epochs, "amp": bool(trainer.amp), "batch": trainer.batch_size,
                "nbs": trainer.args.nbs, "accumulate": trainer.accumulate, "workers": trainer.args.workers,
                "lr0": trainer.args.lr0, "current_lrs": [group["lr"] for group in trainer.optimizer.param_groups],
                "scheduler_base_lrs": list(trainer.scheduler.base_lrs), "scheduler_last_epoch": trainer.scheduler.last_epoch,
                "ema_updates": trainer.ema.updates, "optimizer_state_entries": len(restored_state),
                "saved_scaler": checkpoint.get("scaler"), "active_scaler": trainer.scaler.state_dict(),
                "scaler_note": "The saved scaler is inactive when recovery AMP is disabled.",
                "loaded_best_fitness": trainer.best_fitness, "training_batches": len(trainer.train_loader),
                "validation_batches": len(trainer.test_loader)}
            trainer.best_fitness = -1.0  # Diagnostic model-selection fixture only.
            torch.cuda.reset_peak_memory_stats(trainer.device)
            report["cuda_at_start"] = cuda_memory_snapshot(trainer.device.index or 0, include_driver=True)
            phase_start.append(time.perf_counter())

        def validation_started(validator: Any) -> None:
            report["validation_passes"].append({"training": bool(validator.training),
                "half": bool(validator.args.half), "device": str(validator.device)})
            _require(not validator.args.half, "Validation unexpectedly enabled FP16")

        def epoch_finished(trainer: Any) -> None:
            if "completed_epoch" in report:
                return  # Upstream fires this callback again after final best reload.
            _require(trainer.epoch == start_epoch, "Probe completed an unexpected epoch")
            _require(bool(torch.isfinite(trainer.tloss).all()), "Training loss became non-finite")
            _require(all(math.isfinite(float(value)) for value in trainer.metrics.values()), "Validation metrics became non-finite")
            report.update(completed_epoch=int(trainer.epoch), completed_epoch_human=int(trainer.epoch) + 1,
                actual_training_batches=int(trainer._dg_batch_counter), training_loss=trainer.tloss.detach().cpu().tolist(),
                epoch_validation_metrics=dict(trainer.metrics), training_and_epoch_validation_seconds=time.perf_counter() - phase_start[0],
                cuda_after_epoch=cuda_memory_snapshot(trainer.device.index or 0))
            trainer.stop = True  # Bound the unchanged 200-epoch schedule to one diagnostic epoch.

        model.add_callback("on_train_start", restored)
        model.add_callback("on_val_start", validation_started)
        model.add_callback("on_fit_epoch_end", epoch_finished)
        return cleanup

    train.attach_logging = logging_wrapper
    sys.argv = ["train.py", "--config", str(ROOT / "configs" / "train-stable-fp32.yaml"),
        "--resume", str(prepared), "--resume-name", args.output_name, "--data", str(dataset),
        "--workers", "0", "--batch", "4", "--imgsz", "640", "--no-tensorboard", "--memory-log-interval", "16"]
    begin = time.perf_counter()
    try:
        train.main()
        _require("completed_epoch" in report, "No complete probe epoch was recorded")
        _require(report["actual_training_batches"] == report["restored"]["training_batches"], "Probe exceeded one training epoch")
        _require([item["training"] for item in report["validation_passes"]] == [True, False], "Epoch validation and final best reload did not both complete")
        audits = {name: audit_checkpoint(output / "weights" / name) for name in (f"epoch{start_epoch}.pt", "last.pt", "best.pt")}
        for name, audit in audits.items():
            periodic = name.startswith("epoch")
            _fp32_weights(audit, "ema" if periodic else "model")
            _require(audit["resume_valid"] if periodic else audit["epoch"] == -1, f"Unexpected checkpoint finalization: {name}")
            if periodic:
                _require(audit["epoch"] == start_epoch, "Periodic checkpoint epoch mismatch")
                _require(not any(dtype in {"torch.float16", "torch.bfloat16"} for dtype in audit["optimizer"]["dtype_counts"]), "Optimizer was compressed to FP16")
        report.update(status="passed", checkpoint_audits=audits, final_validation_metrics=dict(model_reference[0].trainer.metrics))
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        raise
    finally:
        train.attach_logging, sys.argv = original_logging, original_argv
        report["elapsed_seconds"] = time.perf_counter() - begin
        report["source_checkpoint_unchanged"] = _checksum(source) == source_checksum
        if not report["source_checkpoint_unchanged"]:
            report.update(status="failed", error="Original checkpoint changed during the probe")
        write_audit_report(ROOT / "reports" / "fp32_recovery_validation.json", report)
    _require(report["source_checkpoint_unchanged"], "Original checkpoint changed during the probe")


if __name__ == "__main__":
    main()
````

## tests/test_checkpoint_audit.py

````python
"""Raw CPU checkpoint tests guard against FP16 buffer/optimizer corruption."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from utils.checkpoints import (
    CheckpointAuditError, assert_checkpoint_resumable, audit_checkpoint, audit_checkpoints,
    audit_raw_checkpoint, discover_checkpoints, tensor_statistics, write_audit_report,
)


class SyntheticEMA(nn.Module):
    def __init__(self, variance: float = 1.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2))
        self.norm = nn.BatchNorm1d(2)
        self.norm.running_var[0] = variance
        self.register_buffer("transient", torch.ones(1), persistent=False)


def checkpoint(epoch: int, ema: nn.Module | None = None) -> dict:
    return {
        "epoch": epoch, "model": None, "ema": ema if ema is not None else SyntheticEMA(),
        "optimizer": {"state": {0: {"step": torch.tensor(2.), "exp_avg": torch.zeros(2), "exp_avg_sq": torch.ones(2)}},
                      "param_groups": [{"params": [0], "lr": .001}]},
        "scaler": {"scale": 65536.0, "growth_factor": 2.0},
    }


def forbid_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("is_available", "device_count", "current_device", "get_device_properties", "memory_stats", "mem_get_info", "synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, Mock(side_effect=AssertionError(f"Audit must not call CUDA {name}")))


def test_finite_fp32_buffer_warns_and_raw_half_overflow_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    forbid_cuda(monkeypatch)
    ema = SyntheticEMA(1e5)
    raw_fp32 = tmp_path / "fp32.pt"
    torch.save(checkpoint(40, ema), raw_fp32)
    original = hashlib.sha256(raw_fp32.read_bytes()).hexdigest()
    report = audit_checkpoint(raw_fp32, register_custom_modules=False)
    assert report["weights_valid"] and report["resume_valid"]
    assert report["epoch"] == 40 and report["epoch_human"] == 41
    assert report["completed_epochs"] == 41
    assert report["ema"]["fp16_finite_overflow_count"] == 1
    variance = next(item for item in report["ema"]["tensors"] if item["name"] == "ema.norm.running_var")
    assert variance["kind"] == "buffer" and variance["dtype"] == "torch.float32"
    assert variance["finite_abs_max"] == 1e5 and variance["fp16_representable"] is False
    assert hashlib.sha256(raw_fp32.read_bytes()).hexdigest() == original
    assert_checkpoint_resumable(raw_fp32, register_custom_modules=False)
    with pytest.raises(CheckpointAuditError, match="outside FP16 range"):
        assert_checkpoint_resumable(raw_fp32, register_custom_modules=False, require_fp16_representable=True)

    raw_half = tmp_path / "fp16.pt"
    torch.save(checkpoint(44, copy.deepcopy(ema).half()), raw_half)
    half_report = audit_checkpoint(raw_half, register_custom_modules=False)
    assert not half_report["weights_valid"] and not half_report["resume_valid"]
    variance = next(item for item in half_report["ema"]["tensors"] if item["name"] == "ema.norm.running_var")
    assert variance["dtype"] == "torch.float16" and variance["posinf"] == 1
    assert half_report["ema"]["invalid_tensors"] == ["ema.norm.running_var"]
    with pytest.raises(CheckpointAuditError, match="ema.norm.running_var"):
        assert_checkpoint_resumable(raw_half, register_custom_modules=False)


def test_finite_weights_do_not_hide_infinite_optimizer_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    forbid_cuda(monkeypatch)
    raw = checkpoint(42)
    raw["optimizer"]["state"][0]["exp_avg_sq"] = torch.tensor([float("inf"), 1.0], dtype=torch.float16)
    path = tmp_path / "optimizer_bad.pt"
    torch.save(raw, path)
    report = audit_checkpoint(path, register_custom_modules=False)
    assert report["weights_valid"] and not report["resume_valid"]
    assert report["optimizer"]["posinf"] == 1
    assert report["optimizer"]["invalid_tensors"] == ["optimizer.state.0.exp_avg_sq"]
    with pytest.raises(CheckpointAuditError, match="optimizer"):
        assert_checkpoint_resumable(path, register_custom_modules=False)


def test_nonpersistent_buffers_are_audited() -> None:
    ema = SyntheticEMA()
    ema.transient[0] = float("nan")
    assert "transient" not in ema.state_dict()
    report = audit_raw_checkpoint(checkpoint(2, ema))
    assert report["ema"]["nan"] == 1 and "ema.transient" in report["ema"]["invalid_tensors"]
    assert not report["resume_valid"]


def test_explicit_parameter_gradients_are_audited_when_present() -> None:
    ema = SyntheticEMA()
    ema.weight.grad = torch.tensor([float("nan"), 0.])
    report = audit_raw_checkpoint(checkpoint(2, ema))
    assert report["ema"]["gradient_tensors"] == 1
    assert "ema.weight.grad" in report["ema"]["invalid_tensors"]
    assert not report["resume_valid"]


def test_parameter_nonfinite_counts_and_finite_stats() -> None:
    values = torch.tensor([3.0, -2.0, float("nan"), float("inf"), -float("inf")])
    report = tensor_statistics(values, "ema.weight", "parameter")
    assert (report["nan"], report["posinf"], report["neginf"]) == (1, 1, 1)
    assert report["finite_count"] == 2 and report["finite_min"] == -2 and report["finite_max"] == 3
    assert not report["valid"]


def test_integer_buffers_are_not_subject_to_half_conversion() -> None:
    report = tensor_statistics(torch.tensor([2 ** 20], dtype=torch.int64), "ema.num_batches_tracked", "buffer")
    assert report["valid"] and report["finite_max"] == 2 ** 20
    assert report["fp16_representable"] is None and report["fp16_finite_overflow_count"] == 0


def test_stripped_checkpoint_is_not_a_resume_candidate(tmp_path: Path) -> None:
    raw = checkpoint(-1)
    raw["optimizer"] = None
    path = tmp_path / "stripped.pt"
    torch.save(raw, path)
    report = audit_checkpoint(path, register_custom_modules=False)
    assert report["weights_valid"] and not report["resume_valid"]
    assert report["epoch_human"] is None and not report["optimizer_unstripped"]


def test_latest_actual_valid_epoch_selected_without_filename_assumptions(tmp_path: Path) -> None:
    early, latest_valid, invalid = tmp_path / "epoch99.pt", tmp_path / "best.pt", tmp_path / "last.pt"
    torch.save(checkpoint(10), early)
    torch.save(checkpoint(30), latest_valid)
    bad = checkpoint(44, SyntheticEMA(1e5).half())
    torch.save(bad, invalid)
    report = audit_checkpoints([early, invalid, latest_valid], register_custom_modules=False)
    assert report["resume_candidate"] == {"path": str(latest_valid.resolve()), "epoch": 30, "epoch_human": 31, "optimizer_unstripped": True}
    assert report["valid_resume_files"] == 2
    output = write_audit_report(tmp_path / "reports/audit.json", report)
    assert json.loads(output.read_text(encoding="utf-8"))["resume_candidate"]["epoch"] == 30
    assert not list(output.parent.glob("*.tmp"))


def test_nonfinite_optimizer_hyperparameter_or_scaler_is_rejected() -> None:
    raw = checkpoint(1)
    raw["optimizer"]["param_groups"][0]["lr"] = float("nan")
    report = audit_raw_checkpoint(raw)
    assert not report["optimizer"]["valid"] and not report["resume_valid"]
    assert report["optimizer"]["nonfinite_scalars"][0]["name"] == "optimizer.param_groups[0].lr"
    raw = checkpoint(1)
    raw["scaler"]["scale"] = float("inf")
    assert not audit_raw_checkpoint(raw)["resume_valid"]


def test_read_failure_is_reported_without_candidate(tmp_path: Path) -> None:
    corrupt = tmp_path / "broken.pt"
    corrupt.write_bytes(b"not a torch checkpoint")
    report = audit_checkpoints([corrupt], register_custom_modules=False)
    assert not report["files"][0]["loaded"] and report["resume_candidate"] is None


def test_discovery_includes_resume_backups_and_honors_bound(tmp_path: Path) -> None:
    weights, backups = tmp_path / "weights", tmp_path / "resume_backups/day1"
    weights.mkdir()
    backups.mkdir(parents=True)
    for path in (weights / "last.pt", weights / "best.pt", backups / "last.pt"):
        path.write_bytes(b"placeholder")
    found = discover_checkpoints(tmp_path, max_files=16)
    assert len(found) == 3 and (backups / "last.pt").resolve() in found
    assert len(discover_checkpoints(tmp_path, max_files=2)) == 2


def test_report_cannot_overwrite_checkpoint(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "last.pt"
    checkpoint_path.write_bytes(b"preserved checkpoint")
    with pytest.raises(ValueError, match="never a checkpoint"):
        write_audit_report(checkpoint_path, {"files": []})
    assert checkpoint_path.read_bytes() == b"preserved checkpoint"
````

## tests/test_checkpoint_precision.py

````python
"""CPU boundaries for FP32 validation, resumable storage and atomic replacement."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import torch_utils

import models.yolo11n_dg as dg


def _trainer(tmp_path: Path) -> dg.DgDetectionTrainer:
    trainer = dg.DgDetectionTrainer.__new__(dg.DgDetectionTrainer)
    model = nn.Sequential(nn.Conv2d(1, 1, 1), nn.BatchNorm2d(1)).eval()
    model[1].running_var.fill_(100000.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 1e-6)
    optimizer.step()
    optimizer.zero_grad()
    for state in optimizer.state.values():
        state["exp_avg"].fill_(1e-9)
        state["exp_avg_sq"].fill_(1e-12)
    trainer.model = model
    trainer.ema = SimpleNamespace(ema=model, updates=1234)
    trainer.optimizer = optimizer
    trainer.scaler = SimpleNamespace(state_dict=lambda: {"scale": 1024., "growth_tracker": 9})
    trainer.args = SimpleNamespace(epochs=200, batch=4, nbs=16, amp=True, plots=False,
                                   save_dir=str(tmp_path), name="precision-test")
    trainer.amp = True
    trainer.epoch, trainer.save_period = 20, 10
    trainer.fitness, trainer.best_fitness = .5, .5
    trainer.metrics = {"metrics/mAP50(B)": .6}
    trainer.wdir = tmp_path / "weights"
    trainer.last, trainer.best = trainer.wdir / "last.pt", trainer.wdir / "best.pt"
    trainer.test_loader = SimpleNamespace(batch_size=4)
    trainer.read_results_csv = Mock(return_value={"epoch": [21], "metrics/mAP50(B)": [.6]})
    trainer.run_callbacks = Mock()
    return trainer


def _checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def test_validation_preserves_large_finite_bn_and_restores_training_amp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    trainer = _trainer(tmp_path)
    expected = {"metrics/mAP50(B)": .6}

    def validate(upstream: dg.DgDetectionTrainer) -> dict[str, float]:
        # This is the installed BaseValidator precision decision. A caller's
        # half=False override alone cannot defeat trainer.amp=True on CUDA.
        model = upstream.ema.ema.half() if upstream.amp else upstream.ema.ema.float()
        assert model[1].running_var.dtype == torch.float32
        assert model[1].running_var.item() == 100000.
        return expected

    monkeypatch.setattr(DetectionTrainer, "validate", validate)
    assert trainer.validate() is expected
    assert trainer.amp is True and trainer.args.amp is True
    assert trainer.dg_last_batch["phase"] == "validation"
    assert trainer.ema.ema[1].running_var.item() == 100000.


def test_validation_failure_restores_exact_amp_object(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    trainer = _trainer(tmp_path)
    original_amp = torch.tensor(True)
    trainer.amp = original_amp
    failure = RuntimeError("simulated validation failure")

    def validate(upstream: dg.DgDetectionTrainer) -> None:
        assert upstream.amp is False
        raise failure

    monkeypatch.setattr(DetectionTrainer, "validate", validate)
    with pytest.raises(RuntimeError) as caught:
        trainer.validate()
    assert caught.value is failure and trainer.amp is original_amp


def test_resumable_fp32_checkpoint_keeps_large_bn_tiny_optimizer_and_metadata(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    trainer.save_model()
    checkpoint = _checkpoint(trainer.last)
    assert checkpoint["epoch"] == 20 and checkpoint["updates"] == 1234
    assert checkpoint["model"] is None and checkpoint["ema"][1].running_var.dtype == torch.float32
    assert checkpoint["ema"][1].running_var.item() == 100000.
    assert checkpoint["scaler"] == {"scale": 1024., "growth_tracker": 9}
    assert checkpoint["train_args"]["nbs"] == 16 and checkpoint["train_args"]["amp"] is True
    assert checkpoint["train_metrics"]["fitness"] == .5
    assert checkpoint["train_results"]["epoch"] == [21]
    for state in checkpoint["optimizer"]["state"].values():
        assert state["exp_avg_sq"].dtype == torch.float32
        assert torch.equal(state["exp_avg_sq"], torch.full_like(state["exp_avg_sq"], 1e-12))
        assert torch.equal(state["exp_avg"], torch.full_like(state["exp_avg"], 1e-9))
    assert next(trainer.ema.ema.parameters()).device.type == "cpu"
    assert trainer.ema.ema[1].running_var.item() == 100000.


def test_best_and_periodic_policy_matches_upstream_with_atomic_sibling_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    trainer = _trainer(tmp_path)
    replacements: list[Path] = []
    original_replace = dg.os.replace

    def replace(source: str | Path, destination: str | Path) -> None:
        source_path, destination_path = Path(source), Path(destination)
        assert source_path.parent == destination_path.parent
        assert source_path.name.endswith(".tmp")
        replacements.append(destination_path)
        original_replace(source, destination)

    monkeypatch.setattr(dg.os, "replace", replace)
    trainer.save_model()
    periodic = trainer.wdir / "epoch20.pt"
    assert replacements == [trainer.last, trainer.best, periodic]
    assert trainer.last.read_bytes() == trainer.best.read_bytes() == periodic.read_bytes()
    best_before, periodic_before = trainer.best.read_bytes(), periodic.read_bytes()
    trainer.epoch, trainer.fitness = 21, .4
    trainer.save_model()
    assert replacements[-1] == trainer.last and len(replacements) == 4
    assert _checkpoint(trainer.last)["epoch"] == 21
    assert trainer.best.read_bytes() == best_before and periodic.read_bytes() == periodic_before
    assert not (trainer.wdir / "epoch21.pt").exists()
    assert not list(trainer.wdir.glob("*.tmp"))


@pytest.mark.parametrize("corrupt", ["parameter", "running_var", "optimizer", "nonpersistent_buffer"])
def test_nonfinite_snapshot_cannot_overwrite_any_healthy_checkpoint(tmp_path: Path, corrupt: str) -> None:
    trainer = _trainer(tmp_path)
    trainer.save_model()
    before = {path: path.read_bytes() for path in (trainer.last, trainer.best, trainer.wdir / "epoch20.pt")}
    if corrupt == "parameter":
        with torch.no_grad():
            next(trainer.ema.ema.parameters()).fill_(float("nan"))
    elif corrupt == "running_var":
        trainer.ema.ema[1].running_var.fill_(float("inf"))
    elif corrupt == "optimizer":
        next(iter(trainer.optimizer.state.values()))["exp_avg_sq"].fill_(float("inf"))
    else:
        trainer.ema.ema.register_buffer("temporary_buffer", torch.tensor(float("nan")), persistent=False)
    with pytest.raises(FloatingPointError, match="existing checkpoint files were preserved"):
        trainer.save_model()
    assert all(path.read_bytes() == data for path, data in before.items())
    assert not list(trainer.wdir.glob("*.tmp"))


def test_atomic_replace_failure_keeps_original_and_cleans_temporary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    trainer = _trainer(tmp_path)
    trainer.save_model()
    before = trainer.last.read_bytes()
    failure = OSError("simulated interrupted atomic replacement")
    monkeypatch.setattr(dg.os, "replace", Mock(side_effect=failure))
    trainer.epoch = 21
    with pytest.raises(OSError) as caught:
        trainer.save_model()
    assert caught.value is failure and trainer.last.read_bytes() == before
    assert not list(trainer.wdir.glob("*.tmp"))


def test_fp32_strip_preserves_bn_without_patching_standard_ultralytics(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    trainer.save_model()
    original_function = torch_utils.strip_optimizer
    result = dg._strip_optimizer_fp32(trainer.last)
    checkpoint = _checkpoint(trainer.last)
    assert result["epoch"] == checkpoint["epoch"] == -1
    assert checkpoint["model"][1].running_var.item() == 100000.
    assert checkpoint["model"][1].running_var.dtype == torch.float32
    assert checkpoint["ema"] is None and checkpoint["optimizer"] is None
    assert all(not parameter.requires_grad for parameter in checkpoint["model"].parameters())
    assert torch_utils.strip_optimizer is original_function


@pytest.mark.parametrize("corrupt", ["running_var", "optimizer"])
def test_strip_rejects_corruption_before_clearing_state_or_overwriting(tmp_path: Path, corrupt: str) -> None:
    trainer = _trainer(tmp_path)
    trainer.save_model()
    checkpoint = _checkpoint(trainer.last)
    if corrupt == "running_var":
        checkpoint["ema"][1].running_var.fill_(float("inf"))
    else:
        next(iter(checkpoint["optimizer"]["state"].values()))["exp_avg_sq"].fill_(float("inf"))
    torch.save(checkpoint, trainer.last)
    before = trainer.last.read_bytes()
    with pytest.raises(FloatingPointError):
        dg._strip_optimizer_fp32(trainer.last)
    assert trainer.last.read_bytes() == before


def test_final_validation_and_stripping_stay_fp32_with_amp_training(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    trainer.save_model()

    class Validator:
        def __init__(self) -> None:
            self.args = SimpleNamespace(half=True, plots=True, compile=True)

        def __call__(self, model: Path) -> dict[str, float]:
            assert self.args.half is False and trainer.amp is False
            checkpoint = _checkpoint(model)
            assert checkpoint["model"][1].running_var.item() == 100000.
            assert checkpoint["model"][1].running_var.dtype == torch.float32
            return {"fitness": .5, "metrics/mAP50(B)": .6}

    trainer.validator = Validator()
    trainer.final_eval()
    assert trainer.amp is True and trainer.args.amp is True
    assert trainer.metrics == {"metrics/mAP50(B)": .6}
    trainer.run_callbacks.assert_called_once_with("on_fit_epoch_end")
    assert _checkpoint(trainer.last)["model"][1].running_var.item() == 100000.


def test_final_validation_failure_restores_amp_and_keeps_fp32_files(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    trainer.save_model()
    failure = RuntimeError("simulated final validation failure")
    trainer.validator = Mock(side_effect=failure)
    trainer.validator.args = SimpleNamespace(half=True, plots=True, compile=True)
    with pytest.raises(RuntimeError) as caught:
        trainer.final_eval()
    assert caught.value is failure and trainer.amp is True
    assert _checkpoint(trainer.last)["model"][1].running_var.item() == 100000.
````

## tests/test_cuda_diagnostics.py

````python
"""Mocked CPU tests: diagnostic persistence must remain usable after a fatal CUDA error."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from utils import cuda_diagnostics as diagnostics


def _forbid_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "is_available", "device_count", "current_device", "get_device_properties", "set_per_process_memory_fraction",
        "memory_stats", "memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved",
        "mem_get_info", "synchronize", "empty_cache",
    ):
        monkeypatch.setattr(torch.cuda, name, Mock(side_effect=AssertionError(f"CUDA {name} must not be called")))


@pytest.mark.parametrize("fraction", [None, .75])
def test_cpu_budget_never_queries_cuda(monkeypatch: pytest.MonkeyPatch, fraction: float | None) -> None:
    _forbid_cuda(monkeypatch)
    result = diagnostics.configure_cuda_budget("cpu", fraction)
    assert result["status"] == "cpu_skipped"
    assert result["devices"] == [] and not result["configured"]


@pytest.mark.parametrize("fraction", [0, -.1, 1.001, float("nan"), float("inf"), True, "0.8"])
def test_invalid_memory_fraction_fails_before_cuda(monkeypatch: pytest.MonkeyPatch, fraction: object) -> None:
    _forbid_cuda(monkeypatch)
    with pytest.raises(ValueError, match="fraction"):
        diagnostics.configure_cuda_budget("0", fraction)  # type: ignore[arg-type]


@pytest.mark.parametrize("device", ["", "cuda", "-1", "mps", "cpu,0", "0,,1", "0,0", "cuda:-1", "cuda:one", "all"])
def test_nonsensical_devices_fail_before_cuda(monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    _forbid_cuda(monkeypatch)
    with pytest.raises(ValueError):
        diagnostics.configure_cuda_budget(device, .8)


def test_budget_applies_to_each_logical_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    properties = [SimpleNamespace(name="GPU zero", total_memory=12 * diagnostics.GIB), SimpleNamespace(name="GPU one", total_memory=8 * diagnostics.GIB)]
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: properties[index])
    apply_limit = Mock()
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", apply_limit)
    result = diagnostics.configure_cuda_budget("0,1", .75)
    assert apply_limit.call_args_list == [call(.75, device=0), call(.75, device=1)]
    assert result["devices"][0]["cap_gib"] == 9
    assert result["devices"][1]["cap_bytes"] == 6 * diagnostics.GIB
    assert result["configured"]


def test_none_fraction_keeps_existing_allocator_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(name="GPU", total_memory=12 * diagnostics.GIB))
    apply_limit = Mock()
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", apply_limit)
    result = diagnostics.configure_cuda_budget("cuda:0", None)
    apply_limit.assert_not_called()
    assert result["status"] == "unchanged" and result["devices"][0]["cap_bytes"] is None


def test_out_of_range_device_does_not_apply_partial_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    properties = Mock()
    apply_limit = Mock()
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", apply_limit)
    with pytest.raises(ValueError, match="sees 1"):
        diagnostics.configure_cuda_budget("0,1", .8)
    properties.assert_not_called()
    apply_limit.assert_not_called()


def test_unavailable_cuda_has_an_explicit_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="existing PyTorch"):
        diagnostics.configure_cuda_budget("0", .8)


def test_default_snapshot_is_allocator_only_without_synchronization(monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_cuda(monkeypatch)
    stats = {
        "allocated_bytes.all.current": 2 * diagnostics.GIB,
        "reserved_bytes.all.current": 4 * diagnostics.GIB,
        "allocated_bytes.all.peak": 5 * diagnostics.GIB,
        "reserved_bytes.all.peak": 6 * diagnostics.GIB,
        "num_ooms": 1, "num_alloc_retries": 3,
    }
    cached = Mock(return_value=stats)
    monkeypatch.setattr(torch.cuda, "memory_stats", cached)
    result = diagnostics.cuda_memory_snapshot("cuda:0")
    cached.assert_called_once_with(0)
    assert result["allocated_gib"] == 2 and result["peak_reserved_bytes"] == 6 * diagnostics.GIB
    assert result["num_ooms"] == 1 and result["num_alloc_retries"] == 3
    assert not result["driver_queried"] and not result["errors"]


def test_snapshot_records_corrupted_context_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_cuda(monkeypatch)
    monkeypatch.setattr(torch.cuda, "memory_stats", Mock(side_effect=RuntimeError("CUDA error: unknown error")))
    result = diagnostics.cuda_memory_snapshot(0)
    assert result["status"] == "allocator_stats_error"
    assert result["errors"][0]["message"] == "CUDA error: unknown error"
    assert not result["driver_queried"]


def test_optional_driver_query_is_explicit_and_errors_are_retained(monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_cuda(monkeypatch)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda index: {})
    monkeypatch.setattr(torch.cuda, "mem_get_info", Mock(side_effect=RuntimeError("device-side assert triggered")))
    result = diagnostics.cuda_memory_snapshot(0, include_driver=True)
    assert result["driver_requested"] and not result["driver_queried"]
    assert result["errors"][0]["operation"] == "mem_get_info"


def test_failure_report_uses_only_cached_data_after_fatal_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _forbid_cuda(monkeypatch)
    tensor = torch.zeros(2, 3)
    monkeypatch.setattr(torch.Tensor, "cpu", Mock(side_effect=AssertionError("No tensor transfer after failure")))
    monkeypatch.setattr(torch.Tensor, "numpy", Mock(side_effect=AssertionError("No tensor value conversion after failure")))
    trainer = SimpleNamespace(
        epoch=3, epochs=200, save_dir=tmp_path / "run",
        dg_last_batch={"images": ["frame.png"], "shape": [8, 3, 640, 640], "label_count": 11, "tensor": tensor},
        dg_last_memory={"allocated_bytes": 1234, "num_ooms": 0},
    )
    try:
        raise RuntimeError("CUDA error: unknown error")
    except RuntimeError as original:
        destination = diagnostics.write_training_failure(tmp_path / "run/failure.json", original, {"device": "0", "batch": 8}, trainer)
    report = json.loads(destination.read_text(encoding="utf-8"))
    assert report["exception"]["message"] == "CUDA error: unknown error"
    assert report["exception"]["type"] == "RuntimeError"
    assert "test_failure_report_uses_only_cached_data_after_fatal_error" in report["traceback"]
    assert "RuntimeError: CUDA error: unknown error" in report["traceback"]
    assert report["cached_cuda_memory"]["allocated_bytes"] == 1234
    assert report["last_batch"]["tensor"]["values"] == "not_read"
    assert report["last_batch"]["tensor"]["shape"] == [2, 3]
    assert report["trainer"]["epoch"] == 3
    assert not list(destination.parent.glob("*.tmp"))


def test_atomic_report_replaces_previous_json_with_explicit_cached_memory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _forbid_cuda(monkeypatch)
    path = tmp_path / "failure.json"
    path.write_text("{\"old\": true}", encoding="utf-8")
    diagnostics.write_training_failure(path, ValueError("bad batch"), {"lr0": float("nan")}, cached_memory={"reserved_gib": 2})
    report = json.loads(path.read_text(encoding="utf-8"))
    assert "old" not in report
    assert report["cached_cuda_memory"] == {"reserved_gib": 2}
    assert report["arguments"]["lr0"] == "nan"


def test_trainer_most_recent_snapshot_takes_priority_over_initial_snapshot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _forbid_cuda(monkeypatch)
    trainer = SimpleNamespace(dg_last_memory={"batch": 11, "allocated_gib": 8})
    path = diagnostics.write_training_failure(
        tmp_path / "failure.json", RuntimeError("CUDA error: unknown error"), {}, trainer,
        cached_memory={"batch": 0, "allocated_gib": 1},
    )
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["cached_cuda_memory"]["batch"] == 11
    assert report["provided_cached_cuda_memory"]["batch"] == 0
````

## tests/test_data.py

````python
"""Regression tests for class semantics, clipping, and sequence-safe conversion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from scripts.auto_label import build_class_map, read_target_names, write_image_manifest
from scripts.convert_dataset import DatasetWriter, assert_valid_audit, convert_coco, convert_voc, masks_to_boxes, sequence_split_map
from utils.data import audit_dataset, clipped_xyxy_to_yolo, load_data_yaml, read_yolo_labels, xywhn_to_xyxy


def test_clipping_is_in_original_pixels() -> None:
    normalized = clipped_xyxy_to_yolo((-20, -10, 120, 60), 100, 50)
    assert normalized == (0.5, 0.5, 1.0, 1.0)
    labels = np.asarray([[0, *normalized]])
    assert np.allclose(xywhn_to_xyxy(labels, 100, 50), [[0, 0, 100, 50]])
    assert clipped_xyxy_to_yolo((10, 20, 10, 30), 100, 50) is None


def test_sequence_cannot_leak_to_validation() -> None:
    with pytest.raises(ValueError, match="assigned more than once"):
        sequence_split_map({"train": ["walking_xyz"], "val": ["walking_xyz"]})
    assert sequence_split_map({"train": ["seq-a"], "val": ["seq-b"]}) == {"seq-a": "train", "seq-b": "val"}


def test_teacher_names_are_mapped_without_inventing_box() -> None:
    mapping, missing = build_class_map({0: "person", 1: "dining table", 2: "cat"}, ["cat", "table", "box", "person"])
    assert mapping == {0: 3, 1: 1, 2: 0}
    assert missing == ["box"]
    exact, absent = build_class_map({0: "dining table"}, ["dining table"])
    assert exact == {0: 0} and absent == []


def test_existing_labels_are_preserved(tmp_path: Path) -> None:
    source = tmp_path / "input.jpg"
    Image.new("RGB", (100, 50)).save(source)
    destination = tmp_path / "out"
    first = DatasetWriter(destination, ["person"], overwrite=False)
    first.write(source, Path("a.jpg"), "train", [(0, (10, 5, 30, 25))])
    first.finish()
    label = destination / "labels/train/a.txt"
    original = label.read_bytes()
    second = DatasetWriter(destination, ["person"], overwrite=False)
    second.write(source, Path("a.jpg"), "train", [])
    second.finish()
    assert label.read_bytes() == original
    assert second.counts["skipped_existing"] == 1


def test_pseudo_label_names_do_not_require_dataset_root(tmp_path: Path) -> None:
    data = tmp_path / "indoor.yaml"
    classes = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "cat", "dog", "box", "laptop", "chair", "table"]
    data.write_text(yaml.safe_dump({"path": str(tmp_path / "future_dataset"), "names": classes, "nc": 12}), encoding="utf-8")
    target_names = read_target_names(data)
    assert target_names == classes
    _, missing = build_class_map({0: "person", 1: "dining table"}, target_names)
    assert "box" in missing and "table" not in missing


def test_image_manifest_contains_paths_and_preserves_labels(tmp_path: Path) -> None:
    source = tmp_path / "frames_帧"
    source.mkdir()
    images = [source / "001.png", source / "002.png"]
    for image in images:
        Image.new("RGB", (8, 8)).save(image)
    label = tmp_path / "labels/001.txt"
    label.parent.mkdir()
    label.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
    original = label.read_bytes()
    manifest = write_image_manifest(images, tmp_path / "pseudo/source_images.txt")
    assert manifest.read_text().splitlines() == [str(image.resolve()) for image in images]
    assert label.read_bytes() == original


def test_missing_annotation_fails_audit(tmp_path: Path) -> None:
    image = tmp_path / "images/val/a.png"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(image)
    data = tmp_path / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(tmp_path), "val": "images/val", "names": ["person"]}), encoding="utf-8")
    report = audit_dataset(data)
    assert report["splits"]["val"]["missing_labels"] == 1
    with pytest.raises(ValueError, match="missing labels"):
        assert_valid_audit(report)


def test_coco_non_contiguous_ids_and_sequence_split(tmp_path: Path) -> None:
    images = tmp_path / "source"
    (images / "seq-a").mkdir(parents=True)
    (images / "seq-b").mkdir(parents=True)
    Image.new("RGB", (100, 50)).save(images / "seq-a/1.png")
    Image.new("RGB", (100, 50)).save(images / "seq-b/2.png")
    annotations = tmp_path / "annotations.json"
    annotations.write_text(json.dumps({
        "categories": [{"id": 99, "name": "dog"}, {"id": 7, "name": "person"}],
        "images": [{"id": 10, "file_name": "seq-a/1.png", "width": 100, "height": 50},
                   {"id": 20, "file_name": "seq-b/2.png", "width": 100, "height": 50}],
        "annotations": [{"id": 1, "image_id": 10, "category_id": 99, "bbox": [-10, 0, 40, 20]}],
    }), encoding="utf-8")
    writer = DatasetWriter(tmp_path / "out", ["person", "dog"], overwrite=False)
    args = argparse.Namespace(images=images, annotations=annotations, aliases={}, include_crowd=False,
                              sequence_splits={"seq-a": "train", "seq-b": "val"}, sequence_depth=1)
    convert_coco(args, writer)
    dataset = writer.finish()
    labels = read_yolo_labels(tmp_path / "out/labels/train/seq-a/1.txt", 2)
    assert labels[0, 0] == 1
    assert np.allclose(labels[0, 1:], [0.15, 0.2, 0.3, 0.4])
    report = audit_dataset(dataset)
    assert report["splits"]["train"]["instances"] == {"person": 0, "dog": 1}
    assert report["splits"]["val"]["empty_negative_labels"] == 1


def test_pascal_voc_one_based_inclusive_coordinates(tmp_path: Path) -> None:
    images = tmp_path / "images"
    annotations = tmp_path / "annotations"
    images.mkdir()
    annotations.mkdir()
    Image.new("RGB", (100, 50)).save(images / "a.png")
    (annotations / "a.xml").write_text(
        "<annotation><filename>a.png</filename><object><name>person</name><bndbox>"
        "<xmin>1</xmin><ymin>1</ymin><xmax>100</xmax><ymax>50</ymax>"
        "</bndbox></object></annotation>", encoding="utf-8",
    )
    writer = DatasetWriter(tmp_path / "out", ["person"], overwrite=False)
    args = argparse.Namespace(images=images, annotations=annotations, aliases={}, include_difficult=False,
                              split="val", sequence_splits=None)
    convert_voc(args, writer)
    assert np.allclose(read_yolo_labels(tmp_path / "out/labels/val/a.txt", 1), [[0, .5, .5, 1, 1]])


def test_semantic_components_and_instance_ids() -> None:
    pytest.importorskip("cv2")
    mask = np.zeros((12, 12), dtype=np.uint8)
    mask[1:4, 1:4] = 1
    mask[7:10, 7:10] = 1
    assert len(masks_to_boxes(mask, {1: 0}, mode="semantic")) == 2
    assert masks_to_boxes(mask, {1: 0}, mode="instance") == [(0, (1, 1, 10, 10))]


def test_invalid_class_and_copied_linux_path_fail(tmp_path: Path) -> None:
    label = tmp_path / "bad.txt"
    label.write_text("7 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        read_yolo_labels(label, 3)
    data = tmp_path / "bad.yaml"
    data.write_text(yaml.safe_dump({"path": str(tmp_path / "nonexistent"), "names": ["person"]}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="local dataset"):
        load_data_yaml(data)
````

## tests/test_deployment.py

````python
"""Deployment correctness: box coordinates, empty prompts, and exact export."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from utils.box_prompt import boxes_to_sam2_prompts, predict_sam2_from_boxes, result_to_prompt_record


def test_pixel_boxes_are_not_normalized() -> None:
    source = torch.tensor([[-5.0, 10.0, 650.0, 450.0]])
    actual = boxes_to_sam2_prompts(source, (480, 640))
    np.testing.assert_array_equal(actual, [[0.0, 10.0, 640.0, 450.0]])
    assert actual.dtype == np.float32 and actual.flags.c_contiguous
    assert source[0, 0].item() == -5.0


@pytest.mark.parametrize("source", [[], np.empty((0, 4)), torch.empty((0, 4))])
def test_empty_boxes(source: Any) -> None:
    assert boxes_to_sam2_prompts(source).shape == (0, 4)


@pytest.mark.parametrize("source", [[[10, 20, 5, 30]], [[0, 0, np.inf, 40]], [[1, 2, 3]]])
def test_invalid_boxes_raise(source: Any) -> None:
    with pytest.raises(ValueError):
        boxes_to_sam2_prompts(source)


def test_no_detections_record_and_sam2_loop() -> None:
    result = SimpleNamespace(orig_shape=(480, 640), boxes=None, names={0: "person"}, path="frame.png")
    record = result_to_prompt_record(result, 7)
    assert record["boxes"] == [] and record["class_ids"] == []
    assert record["frame_index"] == 7
    assert record["coordinate_format"] == "xyxy_original_pixels"
    class Predictor:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def predict(self, **kwargs: Any) -> tuple[Any, Any, Any]:
            self.calls.append(kwargs)
            return np.ones((1, 3, 4)), np.array([0.9]), np.zeros((1, 256, 256))

    predictor = Predictor()
    assert predict_sam2_from_boxes(predictor, []) == []
    assert predictor.calls == []
    output = predict_sam2_from_boxes(predictor, [[1, 2, 3, 4], [2, 3, 4, 5]])
    assert len(output) == len(predictor.calls) == 2
    np.testing.assert_array_equal(predictor.calls[0]["box"], [1, 2, 3, 4])
    assert predictor.calls[0]["multimask_output"] is False


def test_export_fusion_preserves_nonzero_deformable_sampling() -> None:
    from export import configure_export
    from models.dcnv3 import DCNv3
    from models.repconv import RepConv

    torch.manual_seed(13)
    dcn = DCNv3(8, groups=2, backend="pytorch")
    with torch.no_grad():
        dcn.offset.bias.uniform_(-0.4, 0.4)
        dcn.mask.bias.uniform_(-1.0, 1.0)
    model = nn.Sequential(RepConv(8, 8), dcn).eval()
    sample = torch.randn(1, 8, 9, 11)
    before = model(sample).detach()
    assert configure_export(model, "pytorch", "onnx", 17) == 1
    torch.testing.assert_close(model(sample), before, rtol=2e-5, atol=2e-5)
    assert model[0].deploy and dcn.export_mode == "pytorch"
    with pytest.raises(ValueError, match="opset"):
        configure_export(model, "pytorch", "onnx", 12)
    with pytest.raises(ValueError, match="torchvision"):
        configure_export(model, "torchvision", "onnx", 17)


def test_exact_dcn_onnx_runs_with_learned_offsets(tmp_path: Any) -> None:
    """Compare an exported nonzero-offset model against ORT, not a trivial sampler."""
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from models.dcnv3 import DCNv3

    torch.manual_seed(5)
    module = DCNv3(8, groups=2, backend="pytorch").eval().set_export_mode("pytorch")
    with torch.no_grad():
        module.offset.weight.normal_(0.0, 0.04)
        module.offset.bias.uniform_(-0.2, 0.2)
        module.mask.weight.normal_(0.0, 0.1)
    sample = torch.randn(1, 8, 7, 9)
    path = tmp_path / "learned_dcn.onnx"
    with torch.no_grad():
        torch.onnx.export(module, sample, str(path), input_names=["features"], output_names=["out"], opset_version=17)
        expected = module(sample).numpy()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    actual = session.run(None, {"features": sample.numpy()})[0]
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
````

## tests/test_evaluation.py

````python
"""Evaluation tests cover empty predictions, area units, and duplicate matches."""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from utils.evaluation import build_coco_ground_truth, evaluate_coco, fixed_threshold_metrics


def ground_truth() -> dict:
    return {
        "info": {}, "images": [{"id": 1, "file_name": "a.png", "height": 100, "width": 100}],
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "cat"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20], "area": 400, "iscrowd": 0}],
    }


def test_duplicate_predictions_only_match_once() -> None:
    predictions = [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20], "score": .9},
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20], "score": .8},
        {"image_id": 1, "category_id": 2, "bbox": [0, 0, 20, 20], "score": .7},
    ]
    counts = fixed_threshold_metrics(ground_truth(), predictions)
    person = counts["per_class"]["person"]
    assert (person["TP"], person["FP"], person["FN"]) == (1, 1, 0)
    assert person["Precision"] == person["false_discovery_rate"] == .5
    assert counts["per_class"]["cat"]["Recall"] is None
    assert counts["per_class"]["cat"]["FP"] == 1
    assert counts["focus"]["box"]["status"] == "not_in_dataset"


def test_no_predictions_means_false_negatives() -> None:
    person = fixed_threshold_metrics(ground_truth(), [])["per_class"]["person"]
    assert person["TP"] == person["FP"] == 0
    assert person["FN"] == 1 and person["Recall"] == 0
    assert person["Precision"] is None
    assert person["F1"] == 0


def test_area_ap_empty_results_are_zero_and_absent_areas_null() -> None:
    pytest.importorskip("pycocotools.cocoeval")
    metrics = evaluate_coco(ground_truth(), [])
    assert metrics["mAP50_95"] == metrics["AP_small"] == 0
    assert metrics["AP_medium"] is None and metrics["AP_large"] is None
    assert metrics["per_class"]["cat"]["AP50_95"] is None


def test_coco_perfect_small_box() -> None:
    pytest.importorskip("pycocotools.cocoeval")
    predictions = [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20], "score": .9}]
    metrics = evaluate_coco(ground_truth(), predictions)
    assert metrics["AP_small"] == pytest.approx(1.0)


def test_gt_area_uses_original_image_pixels(tmp_path: Path) -> None:
    image = tmp_path / "images/val/a.png"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (1000, 500)).save(image)
    label = tmp_path / "labels/val/a.txt"
    label.parent.mkdir(parents=True)
    label.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    gt, identifiers = build_coco_ground_truth([image], ["person"])
    assert gt["annotations"][0]["bbox"] == pytest.approx([450, 225, 100, 50])
    assert gt["annotations"][0]["area"] == pytest.approx(5000)
    assert identifiers[image.resolve()] == 1
````

## tests/test_initialized_warmup.py

````python
"""CPU regression: only custom DCNv3 backend warmup receives initialized input."""
from __future__ import annotations

import unittest
import warnings
from unittest.mock import Mock, patch

import torch
from torch import nn
from ultralytics.nn.autobackend import AutoBackend

from models.dcnv3 import DCNv3
from models.yolo11n_dg import register_modules


class _SpecializedDCNv3(DCNv3):
    """A subclass must receive the same initialized artificial input."""


def _backend(model: nn.Module | str, *, jit: bool = False, fp16: bool = False,
             triton: bool = True) -> AutoBackend:
    backend = AutoBackend.__new__(AutoBackend)
    nn.Module.__init__(backend)
    backend.model = model
    for name in ("pt", "onnx", "engine", "saved_model", "pb", "nn_module"):
        setattr(backend, name, name == "nn_module")
    backend.jit, backend.fp16, backend.triton = jit, fp16, triton
    backend.device = torch.device("cpu")
    backend.forward = Mock()
    return backend


class InitializedWarmupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(2)
        register_modules()

    def _exercise(self, backend: AutoBackend, *, expect_initialized: bool) -> None:
        original_empty, original_rand = torch.empty, torch.rand

        def poison_empty(*args, **kwargs):
            # Test-only poison makes uninitialized behavior deterministic without
            # sending invalid values to a real model or any native DCN sampler.
            return original_empty(*args, **kwargs).fill_(float("nan"))

        shape = (2, 4, 7, 9)
        with patch.object(torch, "empty", side_effect=poison_empty) as allocations, \
             patch.object(torch, "rand", wraps=original_rand) as nms_boxes, \
             patch.object(torch.cuda, "is_available", side_effect=AssertionError("No CUDA call in this CPU test")):
            backend.warmup(shape)
        repeats = 2 if backend.jit else 1
        self.assertEqual(backend.forward.call_count, repeats)
        # The unchanged upstream NMS warmup still receives one random 84x16
        # box tensor per forward; the CPU implementation executes normally.
        self.assertEqual(nms_boxes.call_count, repeats)
        for call in nms_boxes.call_args_list:
            self.assertEqual(call.args, (1, 84, 16))
            self.assertEqual(call.kwargs["device"], torch.device("cpu"))
        for call in backend.forward.call_args_list:
            probe = call.args[0]
            self.assertEqual(tuple(probe.shape), shape)
            self.assertEqual(probe.dtype, torch.float16 if backend.fp16 else torch.float32)
            self.assertEqual(probe.device.type, "cpu")
            if expect_initialized:
                self.assertTrue(torch.isfinite(probe).all())
                self.assertEqual(probe.count_nonzero().item(), 0)
            else:
                self.assertTrue(torch.isnan(probe).all())
        self.assertEqual(allocations.call_count, 0 if expect_initialized else 1)

    def test_nested_custom_module_warmup_initializes_input_and_preserves_dtype(self) -> None:
        for fp16 in (False, True):
            with self.subTest(fp16=fp16):
                model = nn.Sequential(nn.Identity(), nn.Sequential(DCNv3(4, groups=2, backend="pytorch")))
                self._exercise(_backend(model, fp16=fp16), expect_initialized=True)

    def test_custom_subclass_also_uses_initialized_probe(self) -> None:
        self._exercise(_backend(_SpecializedDCNv3(4, groups=2, backend="pytorch")), expect_initialized=True)

    def test_standard_model_keeps_original_warmup_allocation(self) -> None:
        self._exercise(_backend(nn.Sequential(nn.Conv2d(4, 4, 1))), expect_initialized=False)

    def test_non_module_backend_keeps_original_warmup(self) -> None:
        self._exercise(_backend("plain_model.onnx"), expect_initialized=False)

    def test_traced_custom_module_is_identified_and_jit_repeat_is_preserved(self) -> None:
        model = nn.Sequential(DCNv3(4, groups=2, backend="pytorch")).eval()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", torch.jit.TracerWarning)
            traced = torch.jit.trace(model, torch.zeros(1, 4, 5, 7))
        self.assertTrue(any(getattr(module, "original_name", None) == "DCNv3" for module in traced.modules()))
        self._exercise(_backend(traced, jit=True), expect_initialized=True)

    def test_cpu_warmup_skip_remains_unchanged(self) -> None:
        backend = _backend(DCNv3(4, groups=2, backend="pytorch"), triton=False)
        with patch.object(torch, "empty") as uninitialized, patch.object(torch, "zeros") as initialized:
            backend.warmup((1, 4, 5, 7))
        backend.forward.assert_not_called()
        uninitialized.assert_not_called()
        initialized.assert_not_called()


if __name__ == "__main__":
    unittest.main()
````

## tests/test_integration.py

````python
"""End-to-end parser, ablation, loss, pretrained transfer and checkpoint checks."""
from __future__ import annotations

import copy
import logging
import tempfile
import unittest
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import LOGGER as ULTRALYTICS_LOGGER
from ultralytics.utils.tal import TaskAlignedAssigner

from models.dcnv3 import DCNv3
from models.dyhead import DyDetect
from models.repconv import RepConv
from models.yolo11n_dg import ABLATIONS, build_model, load_model, transfer_pretrained

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "yolo11n-dg.yaml"
WEIGHTS = ROOT / "yolo11n.pt"


def synthetic_batch() -> dict[str, torch.Tensor]:
    return {
        "img": torch.rand(2, 3, 64, 64),
        "batch_idx": torch.tensor([0, 0, 1], dtype=torch.float32),
        "cls": torch.tensor([[0], [1], [2]], dtype=torch.float32),
        "bboxes": torch.tensor([[0.4, 0.4, 0.25, 0.3], [0.75, 0.7, 0.1, 0.2],
                                 [0.5, 0.5, 0.45, 0.45]], dtype=torch.float32),
    }


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(2)
        torch.manual_seed(17)
        cls.old_log_level = ULTRALYTICS_LOGGER.level
        ULTRALYTICS_LOGGER.setLevel(logging.ERROR)
        (ROOT / "reports").mkdir(parents=True, exist_ok=True)
        cls.directory = tempfile.TemporaryDirectory(prefix="dg_integration_", dir=ROOT / "reports")
        cls.work = Path(cls.directory.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.directory.cleanup()
        ULTRALYTICS_LOGGER.setLevel(cls.old_log_level)

    def make_model(self, ablation: str = "full"):
        return build_model(CONFIG, ablation=ablation, nc=3, backend="pytorch",
                           output=self.work / f"yolo11n-{ablation}.yaml")

    def test_all_six_ablations_build_and_use_original_training_contract(self) -> None:
        for ablation, flags in ABLATIONS.items():
            with self.subTest(ablation=ablation):
                wrapper = self.make_model(ablation)
                model = wrapper.model
                expected_stride = [4, 8, 16, 32] if flags["p2"] else [8, 16, 32]
                self.assertEqual(model.stride.tolist(), expected_stride)
                head = model.model[-1]
                self.assertEqual(head.nc, 3)
                self.assertEqual(head.reg_max, 16)
                self.assertEqual(head.no, 67)
                self.assertEqual(isinstance(head, DyDetect), flags["dyhead"])
                self.assertEqual(any(isinstance(m, RepConv) for m in model.modules()), flags["repconv"])
                # DyHead also has DCNv3 space attention independent of backbone DCN flag.
                self.assertEqual(hasattr(model.model[4], "dcn"), flags["dcnv3"])
                # DetectionTrainer normally installs this namespace before loss construction.
                model.args = get_cfg(model.args)
                criterion = model.init_criterion()
                self.assertIsInstance(criterion.assigner, TaskAlignedAssigner)
                model.train()
                batch = synthetic_batch()
                raw = model(batch["img"])
                self.assertEqual([tuple(x.shape) for x in raw],
                                 [(2, 67, 64 // s, 64 // s) for s in expected_stride])
                loss, terms = model.loss(batch, preds=raw)
                self.assertTrue(torch.isfinite(loss).all())
                self.assertTrue(torch.isfinite(terms).all())
                self.assertEqual(terms.numel(), 3)  # box, cls, DFL
                loss.sum().backward()  # Ultralytics 8.3.231 returns the three weighted losses.
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters()))
                for dcn in (m for m in model.modules() if isinstance(m, DCNv3)):
                    self.assertIsNotNone(dcn.offset.weight.grad)
                    self.assertTrue(torch.isfinite(dcn.offset.weight.grad).all())
                    self.assertGreater(dcn.offset.weight.grad.abs().sum().item(), 0)
                model.eval()
                with torch.no_grad():
                    decoded, _ = model(batch["img"])
                self.assertEqual(tuple(decoded.shape), (2, 7, sum((64 // s) ** 2 for s in expected_stride)))

    def test_baseline_state_shapes_match_upstream_yolo11n_exactly(self) -> None:
        config_path = Path(ultralytics.__file__).resolve().parent / "cfg" / "models" / "11" / "yolo11.yaml"
        official_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        official_config["scale"] = "n"
        official = DetectionModel(official_config, nc=3, verbose=False)
        baseline = self.make_model("baseline").model
        actual = {name: tuple(tensor.shape) for name, tensor in baseline.state_dict().items()}
        expected = {name: tuple(tensor.shape) for name, tensor in official.state_dict().items()}
        self.assertEqual(actual, expected)
        self.assertEqual(sum(p.numel() for p in baseline.parameters()), sum(p.numel() for p in official.parameters()))

    @unittest.skipUnless(WEIGHTS.is_file(), "local yolo11n.pt is needed for pretrained integration")
    def test_coco_transfer_preserves_repconv_and_semantic_p3_regression(self) -> None:
        source = YOLO(str(WEIGHTS), task="detect").model.float().eval()
        target = self.make_model("full").model.eval()
        report = transfer_pretrained(target, source)
        self.assertGreater(report["matched_tensors"], 350)
        for index in (3, 5, 7):
            old_conv, rep = source.model[index], target.model[index]
            self.assertIsInstance(rep, RepConv)
            x = torch.randn(2, old_conv.conv.in_channels, 16, 16)
            with torch.no_grad():
                torch.testing.assert_close(rep(x), old_conv(x), rtol=2e-6, atol=2e-6)
            self.assertEqual(rep.conv2.bn.weight.count_nonzero().item(), 0)
        src_head, dst_head = source.model[-1], target.model[-1]
        for old_scale in range(3):
            # P2 creates a new scale 0; pretrained P3/P4/P5 move to 1/2/3.
            self.assertEqual(dst_head.cv2[old_scale + 1][0].conv.weight.shape,
                             src_head.cv2[old_scale][0].conv.weight.shape)
            torch.testing.assert_close(dst_head.cv2[old_scale + 1][0].conv.weight,
                                       src_head.cv2[old_scale][0].conv.weight, rtol=0, atol=0)

    def test_dg_baseline_to_full_transfer_uses_semantic_scale_mapping(self) -> None:
        source = self.make_model("baseline").model.eval()
        target = self.make_model("full").model.eval()
        # Distinct regression kernels reveal accidental same-index P2 mapping.
        with torch.no_grad():
            for index, branch in enumerate(source.model[-1].cv2):
                branch[0].conv.weight.fill_(0.03 * (index + 1))
        transfer_pretrained(target, source)
        for index, branch in enumerate(source.model[-1].cv2):
            torch.testing.assert_close(target.model[-1].cv2[index + 1][0].conv.weight,
                                       branch[0].conv.weight, rtol=0, atol=0)

    def test_matching_custom_architecture_transfers_every_state_tensor(self) -> None:
        source = self.make_model("full").model.eval()
        target = self.make_model("full").model.eval()
        report = transfer_pretrained(target, source)
        self.assertEqual(report["matched_tensors"], len(target.state_dict()))
        for key, tensor in source.state_dict().items():
            torch.testing.assert_close(target.state_dict()[key], tensor, rtol=0, atol=0)

    def test_checkpoint_save_reload_preserves_outputs_and_classes(self) -> None:
        wrapper = self.make_model("full")
        wrapper.model.names = {0: "person", 1: "cat", 2: "dog"}
        wrapper.model.eval()
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            expected, _ = wrapper.model(x)
        checkpoint = self.work / "full_roundtrip.pt"
        wrapper.save(str(checkpoint))
        restored = load_model(checkpoint)
        restored.model.eval()
        with torch.no_grad():
            actual, _ = restored.model(x)
        # Upstream YOLO.save stores FP16 parameters and reloads them as FP32.
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
        self.assertEqual(restored.model.names, {0: "person", 1: "cat", 2: "dog"})
        self.assertEqual(restored.model.stride.tolist(), [4, 8, 16, 32])

    def test_full_inference_fusion_is_equivalent_and_keeps_dcn(self) -> None:
        model = self.make_model("full").model.eval()
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            expected, _ = model(x)
        fused = copy.deepcopy(model).fuse(verbose=False)
        self.assertTrue(all(m.deploy for m in fused.modules() if isinstance(m, RepConv)))
        self.assertEqual(sum(isinstance(m, DCNv3) for m in fused.modules()),
                         sum(isinstance(m, DCNv3) for m in model.modules()))
        with torch.no_grad():
            actual, _ = fused(x)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
````

## tests/test_modules.py

````python
"""Numerical contracts for fusion, DCN fallback parity, gradients and head outputs.

Run in the existing conda environment: python -m unittest tests.test_modules -v
"""
from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from models.repconv import RepConv
from models.dcnv3 import DCNv3, DCNv3_C3k2, _official_function, _torchvision_function, dcnv3_core_pytorch, dcnv3_core_torchvision
from models.dyhead import DyDetect, DyHeadBlock


class ModuleContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(2)
        torch.manual_seed(7)

    def test_repconv_eval_fusion_grouped_identity_and_stride(self) -> None:
        for c1, c2, stride, groups, dilation in [(8, 8, 1, 2, 1), (8, 16, 2, 2, 1), (8, 8, 1, 4, 2)]:
            module = RepConv(c1, c2, s=stride, g=groups, d=dilation)
            # Nontrivial running statistics and affine terms verify complete BN folding.
            with torch.no_grad():
                for layer in module.modules():
                    if isinstance(layer, nn.BatchNorm2d):
                        layer.running_mean.normal_()
                        layer.running_var.uniform_(0.2, 2.0)
                        layer.weight.uniform_(-1.0, 1.0)
                        layer.bias.normal_()
            module.eval()
            sample = torch.randn(2, c1, 13, 15)
            expected = module(sample)
            deployed = copy.deepcopy(module).switch_to_deploy()
            torch.testing.assert_close(expected, deployed(sample), rtol=2e-5, atol=2e-5)
            self.assertFalse(any(isinstance(layer, nn.BatchNorm2d) for layer in deployed.modules()))
            self.assertIs(deployed.switch_to_deploy(), deployed)

    def test_repconv_refuses_train_batch_stat_fusion(self) -> None:
        with self.assertRaises(RuntimeError):
            RepConv(8, 8).switch_to_deploy()

    def test_dcn_zero_offsets_uniform_masks_are_depthwise_average(self) -> None:
        x = torch.randn(2, 8, 9, 11, dtype=torch.float64)
        for stride, dilation in [(1, 1), (2, 1), (1, 2)]:
            out_h, out_w = (x.shape[-2] - 1) // stride + 1, (x.shape[-1] - 1) // stride + 1
            offsets = torch.zeros(2, 2, 9, 2, out_h, out_w, dtype=x.dtype)
            masks = torch.full((2, 2, 9, out_h, out_w), 1 / 9, dtype=x.dtype)
            actual = dcnv3_core_pytorch(x, offsets, masks, 3, stride, dilation, 2)
            expected = F.conv2d(x, torch.full((8, 1, 3, 3), 1 / 9, dtype=x.dtype),
                                stride=stride, padding=dilation, dilation=dilation, groups=8)
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_dcn_xy_order_and_scaled_regular_grid(self) -> None:
        # Image y*100+x exposes x/y reversals, not just translational parity.
        yy, xx = torch.meshgrid(torch.arange(11), torch.arange(13), indexing="ij")
        x = (yy * 100 + xx).reshape(1, 1, 11, 13).double()
        offsets = torch.zeros(1, 1, 9, 2, 11, 13, dtype=torch.float64)
        offsets[:, :, :, 0] = 0.25
        offsets[:, :, :, 1] = -0.5
        masks = torch.zeros(1, 1, 9, 11, 13, dtype=torch.float64)
        # x-major k=2 means dx=-1, dy=+1, not dx=+1,dy=-1.
        masks[:, :, 2] = 1
        result = dcnv3_core_pytorch(x, offsets, masks, 3, groups=1, offset_scale=0.5)
        expected = 100 * (5 + 0.5 * (1 - 0.5)) + (6 + 0.5 * (-1 + 0.25))
        self.assertAlmostEqual(result[0, 0, 5, 6].item(), expected, places=10)

    @unittest.skipIf(_torchvision_function() is None, "torchvision native ops unavailable")
    def test_torchvision_and_pytorch_match_values_and_first_gradients(self) -> None:
        for stride, dilation, offset_scale in [(1, 1, 1.0), (2, 2, 0.7), (1, 1, 1.3)]:
            out_h, out_w = (7 - 1) // stride + 1, (9 - 1) // stride + 1
            x = torch.randn(1, 4, 7, 9, dtype=torch.float64, requires_grad=True)
            offsets = (torch.randn(1, 2, 9, 2, out_h, out_w, dtype=torch.float64) * 0.2).requires_grad_()
            logits = torch.randn(1, 2, 9, out_h, out_w, dtype=torch.float64, requires_grad=True)
            masks = logits.softmax(2)
            portable = dcnv3_core_pytorch(x, offsets, masks, 3, stride, dilation, 2, offset_scale)
            native = dcnv3_core_torchvision(x, offsets, masks, 3, stride, dilation, 2, offset_scale)
            torch.testing.assert_close(portable, native, rtol=1e-10, atol=1e-10)
            weights = torch.randn_like(portable)
            pg = torch.autograd.grad((portable * weights).sum(), (x, offsets, logits), retain_graph=True)
            ng = torch.autograd.grad((native * weights).sum(), (x, offsets, logits))
            for left, right in zip(pg, ng):
                torch.testing.assert_close(left, right, rtol=1e-9, atol=1e-9)

    def test_dcn_predictors_train_and_state_dict_is_backend_independent(self) -> None:
        module = DCNv3(8, groups=2, backend="pytorch")
        sample = torch.randn(2, 8, 9, 11, requires_grad=True)
        module(sample).square().mean().backward()
        for name in ("offset", "mask", "input_proj", "output_proj"):
            gradient = getattr(module, name).weight.grad
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)
        restored = DCNv3(8, groups=2, backend="pytorch")
        restored.load_state_dict(module.state_dict(), strict=True)
        torch.testing.assert_close(module(sample.detach()), restored(sample.detach()))

    def test_auto_fallback_only_for_unavailable_operator(self) -> None:
        module = DCNv3(4, groups=2, backend="auto")
        x = torch.randn(1, 4, 5, 7)
        offsets = torch.zeros(1, 2, 9, 2, 5, 7)
        masks = torch.full((1, 2, 9, 5, 7), 1 / 9)
        expected = dcnv3_core_pytorch(x, offsets, masks, 3, groups=2)
        with patch("models.dcnv3._torchvision_function", return_value=None):
            actual = module._sample(x, offsets, masks)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(module._failed_backends, {"torchvision"})
        # Once absence is known, do not rediscover it on every feature level.
        with patch("models.dcnv3.dcnv3_core_torchvision") as native:
            torch.testing.assert_close(module._sample(x, offsets, masks), expected)
            native.assert_not_called()

    def test_auto_does_not_retry_cuda_context_oom_or_unexpected_errors(self) -> None:
        x = torch.randn(1, 4, 5, 7)
        offsets = torch.zeros(1, 2, 9, 2, 5, 7)
        masks = torch.full((1, 2, 9, 5, 7), 1 / 9)
        failures = [
            RuntimeError("CUDA error: unknown error"),
            RuntimeError("CUDA error: an illegal memory access was encountered"),
            RuntimeError("CUDA error: device-side assert triggered"),
            torch.cuda.OutOfMemoryError("CUDA out of memory. Simulated allocation failure."),
            RuntimeError("offset.shape[1] is not valid"),
        ]
        for failure in failures:
            with self.subTest(error=str(failure)):
                module = DCNv3(4, groups=2, backend="auto")
                with patch("models.dcnv3.dcnv3_core_torchvision", side_effect=failure), \
                     patch("models.dcnv3.dcnv3_core_pytorch") as fallback:
                    with self.assertRaises(type(failure)) as caught:
                        module._sample(x, offsets, masks)
                    self.assertIs(caught.exception, failure)
                    fallback.assert_not_called()
                self.assertEqual(module._failed_backends, set())

    def test_discovery_does_not_hide_cuda_context_failures(self) -> None:
        failure = RuntimeError("CUDA error: unknown error during extension discovery")
        # Bypass the discovery caches without modifying their process-global state.
        with patch("models.dcnv3.importlib.import_module", side_effect=failure):
            with self.assertRaises(RuntimeError) as caught:
                _official_function.__wrapped__()
            self.assertIs(caught.exception, failure)
        with patch("builtins.__import__", side_effect=failure):
            with self.assertRaises(RuntimeError) as caught:
                _torchvision_function.__wrapped__()
            self.assertIs(caught.exception, failure)

    def test_debug_nonfinite_values_stop_before_sampling(self) -> None:
        good_x = torch.randn(1, 4, 5, 7)
        good_offsets = torch.zeros(1, 2, 9, 2, 5, 7)
        good_masks = torch.full((1, 2, 9, 5, 7), 1 / 9)
        for bad_index, name in enumerate(("projected_features", "offsets", "masks")):
            with self.subTest(tensor=name):
                module = DCNv3(4, groups=2, backend="auto").set_debug_checks()
                tensors = [good_x.clone(), good_offsets.clone(), good_masks.clone()]
                tensors[bad_index].reshape(-1)[0] = float("nan")
                with patch("models.dcnv3.dcnv3_core_torchvision") as native, \
                     patch("models.dcnv3.dcnv3_core_pytorch") as fallback:
                    with self.assertRaisesRegex(FloatingPointError, f"non-finite {name}"):
                        module._sample(*tensors)
                    native.assert_not_called()
                    fallback.assert_not_called()

    def test_debug_extreme_offsets_stop_without_clipping(self) -> None:
        module = DCNv3(4, groups=2, backend="auto").set_debug_checks()
        x = torch.randn(1, 4, 5, 7)
        offsets = torch.full((1, 2, 9, 2, 5, 7), float(2**31))
        original = offsets.clone()
        masks = torch.full((1, 2, 9, 5, 7), 1 / 9)
        with patch("models.dcnv3.dcnv3_core_torchvision") as native:
            with self.assertRaisesRegex(FloatingPointError, "native-index safety range"):
                module._sample(x, offsets, masks)
            native.assert_not_called()
        torch.testing.assert_close(offsets, original)

    def test_debug_mode_is_optional_and_compatible_with_old_modules(self) -> None:
        module = DCNv3(4, groups=2, backend="pytorch").eval()
        with torch.no_grad():
            module.offset.bias.uniform_(-0.2, 0.2)
            module.mask.bias.normal_()
        sample = torch.randn(1, 4, 5, 7)
        keys = set(module.state_dict())
        with patch.dict("os.environ", {"DG_DCNV3_DEBUG": "0"}):
            self.assertFalse(module._debug_enabled())
            with patch.object(module, "_check_sampling_numbers") as diagnostics:
                expected = module(sample)
                diagnostics.assert_not_called()
            module.set_debug_checks()
            torch.testing.assert_close(module(sample), expected)
            self.assertEqual(set(module.state_dict()), keys)
            # Old torch.save(module) checkpoints have no debug_checks attribute.
            del module.debug_checks
            self.assertFalse(module._debug_enabled())
        with patch.dict("os.environ", {"DG_DCNV3_DEBUG": "1"}):
            self.assertTrue(module._debug_enabled())
            torch.testing.assert_close(module(sample), expected)

    def test_c3k2_export_split_retains_dcn_residual(self) -> None:
        module = DCNv3_C3k2(8, 16, n=1, groups=2, backend="pytorch").eval()
        x = torch.randn(2, 8, 9, 11)
        torch.testing.assert_close(module(x), module.forward_split(x))
        module.dcn.set_export_mode("conv")
        torch.testing.assert_close(module(x), module.forward_split(x))

    def test_dyhead_shapes_and_both_detection_tasks_train(self) -> None:
        block = DyHeadBlock(8, groups=2, backend="pytorch")
        features = [torch.randn(2, 8, side, side, requires_grad=True) for side in [16, 8, 4, 2]]
        outputs = block(features)
        self.assertEqual([x.shape for x in outputs], [x.shape for x in features])
        sum(x.square().mean() for x in outputs).backward()
        self.assertGreater(block.scale_attention[-1].weight.grad.abs().sum().item(), 0)
        self.assertGreater(block.spatial_align.offset.weight.grad.abs().sum().item(), 0)
        self.assertGreater(block.task_attention.coefficients[-1].weight.grad.abs().sum().item(), 0)
        head = DyDetect(nc=3, ch=(8, 16, 32, 64), hidden=8, groups=2, backend="pytorch")
        inputs = [torch.randn(2, c, side, side) for c, side in zip((8, 16, 32, 64), (16, 8, 4, 2))]
        raw = head(inputs)
        self.assertEqual([tuple(x.shape) for x in raw], [(2, 67, s, s) for s in (16, 8, 4, 2)])
        sum(x.square().mean() for x in raw).backward()
        for gates in (head.regression_gates, head.classification_gates):
            self.assertGreater(gates[0].layers[-1].weight.grad.abs().sum().item(), 0)
        head.stride = torch.tensor([4.0, 8.0, 16.0, 32.0])
        head.eval()
        decoded, _ = head(inputs)
        self.assertEqual(tuple(decoded.shape), (2, 7, 16**2 + 8**2 + 4**2 + 2**2))


if __name__ == "__main__":
    unittest.main()
````

## tests/test_resume_recovery.py

````python
"""CPU recovery tests: retain optimizer state, apply explicit policy, preserve source runs."""
from __future__ import annotations

import copy
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import torch_utils

import train
from models.yolo11n_dg import DgDetectionTrainer
from utils.checkpoints import CheckpointAuditError

ROOT = Path(__file__).resolve().parents[1]


def _cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    # AdamW's real CPU implementation checks CUDA availability for graph capture.
    # Answer that metadata check locally; every actual driver operation is forbidden.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.cuda, "is_built", lambda: False)
    for name in ("device_count", "current_device", "get_device_properties", "get_device_name", "memory_stats",
                 "mem_get_info", "synchronize", "empty_cache", "is_current_stream_capturing"):
        monkeypatch.setattr(torch.cuda, name, Mock(side_effect=AssertionError(f"CPU recovery test must not call CUDA {name}")))


def _checkpoint_args(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(amp=True, lr0=.001, nbs=16, workers=8, project=str(tmp_path / "runs"),
                           name="original", save_dir=str(tmp_path / "runs/original"), exist_ok=False)


def _resume_trainer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runtime: dict[str, Any]) -> DgDetectionTrainer:
    restored = _checkpoint_args(tmp_path)

    def restore_checkpoint_arguments(self: Any, overrides: dict[str, Any]) -> None:
        # Emulate the upstream policy that replaces CLI/preset arguments with the
        # saved checkpoint configuration; test our policy AFTER that replacement.
        self.args, self.resume = copy.deepcopy(restored), True

    monkeypatch.setattr(DetectionTrainer, "check_resume", restore_checkpoint_arguments)
    trainer = DgDetectionTrainer.__new__(DgDetectionTrainer)
    trainer.dg_runtime = copy.deepcopy(runtime)
    return trainer


def test_recovery_preset_retains_architecture_schedule_and_explicit_stability_changes() -> None:
    settings = train.load_training_settings(ROOT / "configs/train-stable-fp32.yaml")
    assert settings["epochs"] == 200 and settings["imgsz"] == 640
    assert settings["batch"] == 4 and settings["nbs"] == 16
    assert settings["cos_lr"] is True and settings["optimizer"] == "AdamW"
    assert settings["amp"] is False and settings["lr0"] == .0003
    runtime = settings["dg_runtime"]
    assert runtime["resume_overrides"] == {"amp": False, "lr0": .0003}
    assert runtime["resume_name"] == "yolo11n_dg_b4_recovered_fp32"
    assert runtime["dcn_debug_checks"] is True and runtime["cuda_debug"] is False


def test_runtime_is_available_before_upstream_constructor_resume_check(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runtime = {"resume_overrides": {"amp": False, "lr0": .0003}}
    _resume_trainer(monkeypatch, tmp_path, runtime)

    def upstream_constructor(self: Any, *args: Any, **kwargs: Any) -> None:
        assert self.dg_runtime == runtime
        self.check_resume({})

    monkeypatch.setattr(DetectionTrainer, "__init__", upstream_constructor)
    trainer = DgDetectionTrainer(overrides={"device": "cpu"}, dg_runtime=runtime)
    assert trainer.args.amp is False and trainer.args.lr0 == .0003
    runtime["resume_overrides"]["lr0"] = .8
    assert trainer.dg_runtime["resume_overrides"]["lr0"] == .0003


def test_bounded_recovery_overrides_replace_checkpoint_values(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    recovery = {"amp": False, "lr0": .0003, "nbs": 32, "workers": 0}
    trainer = _resume_trainer(monkeypatch, tmp_path, {"resume_overrides": recovery})
    trainer.check_resume({"amp": True, "lr0": .1})
    assert trainer.args.amp is False and trainer.args.lr0 == .0003
    assert trainer.args.nbs == 32 and trainer.args.workers == 0
    assert trainer.dg_resume_overrides == recovery
    assert trainer.args.name == "original"


@pytest.mark.parametrize("recovery", [
    {"optimizer": "SGD"}, {"data": "another.yaml"}, {"nbs": 0}, {"nbs": 1.5}, {"nbs": True},
    {"amp": "false"}, {"amp": 0}, {"lr0": float("nan")}, {"lr0": float("inf")}, {"lr0": 0},
    {"lr0": -.01}, {"lr0": True}, {"workers": -1},
])
def test_invalid_recovery_overrides_are_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, recovery: dict[str, Any]) -> None:
    trainer = _resume_trainer(monkeypatch, tmp_path, {"resume_overrides": recovery})
    with pytest.raises(ValueError):
        trainer.check_resume({})


def test_resume_fork_changes_output_arguments_and_preserves_source_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source = tmp_path / "runs/original"
    source.mkdir(parents=True)
    source_csv = source / "results.csv"
    source_csv.write_text("epoch,loss\n21,0.9\n", encoding="utf-8")
    before = source_csv.read_bytes()
    trainer = _resume_trainer(monkeypatch, tmp_path, {"resume_name": "recovery_fp32", "resume_overrides": {"amp": False}})
    trainer.check_resume({})
    assert trainer.args.name == "recovery_fp32"
    assert Path(trainer.args.save_dir) == tmp_path / "runs/recovery_fp32"
    assert trainer.args.exist_ok is True
    assert source_csv.read_bytes() == before


def test_nonempty_recovery_directory_collision_does_not_touch_either_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source, destination = tmp_path / "runs/original", tmp_path / "runs/recovery_fp32"
    source.mkdir(parents=True)
    destination.mkdir()
    original, other = source / "last.pt", destination / "results.csv"
    original.write_bytes(b"original checkpoint")
    other.write_bytes(b"another experiment")
    trainer = _resume_trainer(monkeypatch, tmp_path, {"resume_name": "recovery_fp32"})
    with pytest.raises(FileExistsError, match="not empty"):
        trainer.check_resume({})
    assert original.read_bytes() == b"original checkpoint" and other.read_bytes() == b"another experiment"


def _optimizer_and_scheduler(model: nn.Module, lr: float) -> tuple[torch.optim.AdamW, torch.optim.lr_scheduler.LambdaLR]:
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW([
        {"params": [parameters[0]], "weight_decay": .0005},
        {"params": [parameters[1]], "weight_decay": 0.},
        {"params": [parameters[2]], "weight_decay": 0.},
    ], lr=lr, betas=(.937, .999))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: .8 ** epoch)
    return optimizer, scheduler


def _tiny_model() -> nn.Module:
    model = nn.Linear(2, 2)
    model.register_parameter("extra", nn.Parameter(torch.ones(1)))
    return model


def _cpu_scaler() -> torch.cuda.amp.GradScaler:
    # Recreate the CPU state representation used by GradScaler unpickling. The
    # REAL load_state_dict/state_dict methods operate on these host tensors;
    # no scale/step kernel or CUDA lazy initialization is invoked in this test.
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    scaler.__setstate__({
        "_enabled": True, "_init_scale": 1., "_scale": torch.tensor(1.),
        "_growth_factor": 2., "_backoff_factor": .5, "_growth_interval": 2000,
        "_init_growth_tracker": 0, "_growth_tracker": torch.tensor(0, dtype=torch.int32),
    })
    return scaler


def _state_trainer(lr: float) -> DgDetectionTrainer:
    trainer = DgDetectionTrainer.__new__(DgDetectionTrainer)
    trainer.args = SimpleNamespace(lr0=lr)
    trainer.dg_resume_overrides = {"lr0": lr}
    trainer.model = _tiny_model()
    trainer.optimizer, trainer.scheduler = _optimizer_and_scheduler(trainer.model, lr)
    trainer.scaler = _cpu_scaler()
    trainer.ema = True  # Upstream reconstructs the real ModelEMA on this CPU model.
    return trainer


def _assert_optimizer_moments_restored(optimizer: torch.optim.AdamW, saved: dict[str, Any]) -> None:
    for group, saved_group in zip(optimizer.param_groups, saved["param_groups"]):
        for parameter, saved_id in zip(group["params"], saved_group["params"]):
            restored = optimizer.state[parameter]
            for key in ("step", "exp_avg", "exp_avg_sq"):
                assert torch.equal(restored[key], saved["state"][saved_id][key])


def test_real_adamw_moments_scaler_and_lambdalr_rebase_exactly_once(monkeypatch: pytest.MonkeyPatch) -> None:
    _cpu_only(monkeypatch)
    source_model = _tiny_model()
    source_optimizer, source_scheduler = _optimizer_and_scheduler(source_model, .001)
    for step in range(2):
        source_optimizer.zero_grad()
        for index, parameter in enumerate(source_model.parameters()):
            parameter.grad = torch.full_like(parameter, .1 * (step + 1) * (index + 1))
        source_optimizer.step()
        source_scheduler.step()
    saved_optimizer = copy.deepcopy(source_optimizer.state_dict())
    saved_scaler = {"scale": 2048., "growth_factor": 2., "backoff_factor": .5, "growth_interval": 1000, "_growth_tracker": 17}
    checkpoint = {"optimizer": saved_optimizer, "scaler": saved_scaler, "ema": copy.deepcopy(source_model),
                  "updates": 107, "best_fitness": .41, "train_args": {"lr0": .001}}
    trainer = _state_trainer(.0003)
    trainer._load_checkpoint_state(checkpoint)
    _assert_optimizer_moments_restored(trainer.optimizer, saved_optimizer)
    assert trainer.scaler.state_dict() == saved_scaler
    assert trainer.best_fitness == .41 and trainer.ema.updates == 107
    for key, value in checkpoint["ema"].state_dict().items():
        assert torch.equal(trainer.ema.ema.state_dict()[key], value)
    assert trainer.scheduler.base_lrs == pytest.approx([.0003] * 3)
    for group, saved_group in zip(trainer.optimizer.param_groups, saved_optimizer["param_groups"]):
        assert group["initial_lr"] == pytest.approx(saved_group["initial_lr"] * .3)
        assert group["lr"] == pytest.approx(saved_group["lr"] * .3)

    # A later FP32 checkpoint records the new base LR. Resuming that checkpoint
    # must restore its schedule once, without multiplying an additional .3.
    next_checkpoint = {**checkpoint, "optimizer": copy.deepcopy(trainer.optimizer.state_dict()),
                       "scaler": copy.deepcopy(trainer.scaler.state_dict()),
                       "ema": copy.deepcopy(trainer.ema.ema), "train_args": {"lr0": .0003}}
    second = _state_trainer(.0003)
    second._load_checkpoint_state(next_checkpoint)
    _assert_optimizer_moments_restored(second.optimizer, next_checkpoint["optimizer"])
    assert second.scaler.state_dict() == saved_scaler
    assert second.scheduler.base_lrs == pytest.approx([.0003] * 3)
    assert [group["lr"] for group in second.optimizer.param_groups] == pytest.approx([group["lr"] for group in trainer.optimizer.param_groups])
    assert [group["initial_lr"] for group in second.optimizer.param_groups] == pytest.approx([.0003] * 3)
    second.scheduler.last_epoch = source_scheduler.last_epoch
    second.optimizer.step()  # No gradients: preserve moments, follow the real scheduler call order.
    second.scheduler.step()
    assert [group["lr"] for group in second.optimizer.param_groups] == pytest.approx([.0003 * .8 ** 3] * 3)


def test_bad_resume_preflight_stops_before_model_loading_or_device_selection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _cpu_only(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(ROOT / "configs/train-stable-fp32.yaml"),
                                      "--resume", str(tmp_path / "bad.pt"), "--device", "0", "--no-tensorboard"])
    monkeypatch.setenv("DG_DCNV3_DEBUG", "0")
    monkeypatch.setenv("CUDA_LAUNCH_BLOCKING", "0")
    monkeypatch.setattr(train, "ensure_conda", Mock())
    monkeypatch.setattr(train, "setup_logging", Mock())
    failure = CheckpointAuditError("raw EMA running_var is Inf")
    preflight = Mock(side_effect=failure)
    model_loader, device_selector, budget = Mock(), Mock(), Mock()
    monkeypatch.setattr(train, "assert_checkpoint_resumable", preflight)
    monkeypatch.setattr(train, "load_model", model_loader)
    monkeypatch.setattr(torch_utils, "select_device", device_selector)
    monkeypatch.setattr(train, "configure_cuda_budget", budget)
    with pytest.raises(CheckpointAuditError) as caught:
        train.main()
    assert caught.value is failure
    preflight.assert_called_once()
    model_loader.assert_not_called()
    device_selector.assert_not_called()
    budget.assert_not_called()


def test_explicit_cli_recovery_options_override_preset_through_partial_trainer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _cpu_only(monkeypatch)
    source = tmp_path / "original/weights/epoch20.pt"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"preserved source checkpoint")
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(ROOT / "configs/train-stable-fp32.yaml"),
                                      "--resume", str(source), "--device", "cpu", "--no-tensorboard",
                                      "--no-amp", "--lr0", ".0002", "--resume-name", "explicit_recovery"])
    monkeypatch.setenv("DG_DCNV3_DEBUG", "0")
    monkeypatch.setenv("CUDA_LAUNCH_BLOCKING", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(train, "ensure_conda", Mock())
    monkeypatch.setattr(train, "setup_logging", Mock())
    preset = train.load_training_settings(ROOT / "configs/train-stable-fp32.yaml")
    preset["dg_runtime"]["resume_overrides"] = {"amp": True, "lr0": .0008}
    monkeypatch.setattr(train, "load_training_settings", Mock(return_value=preset))
    monkeypatch.setattr(train, "assert_checkpoint_resumable", Mock(return_value={"completed_epochs": 21}))
    monkeypatch.setattr(torch_utils, "init_seeds", Mock())
    data = tmp_path / "local-data.yaml"
    monkeypatch.setattr(train, "resolve_data_config", lambda path: data)
    original_loader = train.load_yaml
    monkeypatch.setattr(train, "load_yaml", lambda path: {"names": ["person", "cat", "dog"]} if Path(path) == data else original_loader(path))
    model = SimpleNamespace(model=SimpleNamespace(yaml={"dg": {"p2": True}}), overrides={"model": "saved-architecture.yaml"},
                            trainer=SimpleNamespace(save_dir=tmp_path), train=Mock())
    model_loader = Mock(return_value=model)
    monkeypatch.setattr(train, "load_model", model_loader)
    cleanup, logging_setup = Mock(), Mock()
    logging_setup.return_value = cleanup
    monkeypatch.setattr(train, "attach_logging", logging_setup)
    train.main()
    arguments = model.train.call_args.kwargs
    factory = arguments["trainer"]
    assert isinstance(factory, partial) and factory.func is DgDetectionTrainer
    runtime = factory.keywords["dg_runtime"]
    assert runtime["resume_overrides"] == {"amp": False, "lr0": .0002}
    assert runtime["resume_name"] == "explicit_recovery"
    assert arguments["amp"] is False and arguments["lr0"] == .0002
    assert arguments["resume"] == str(source.resolve()) and arguments["model"] == "saved-architecture.yaml"
    assert "dg_runtime" not in arguments and "resume_name" not in arguments and "dcn_debug_checks" not in arguments
    assert source.read_bytes() == b"preserved source checkpoint"
    model_loader.assert_called_once_with(source.resolve())
    cleanup.assert_called_once_with()
````

## tests/test_training_runtime.py

````python
"""CPU/mock boundaries for local presets, batch memory limits and crash metadata."""
from __future__ import annotations

import logging
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER as ULTRALYTICS_LOGGER
from ultralytics.utils import torch_utils

import train
from models.yolo11n_dg import DgDetectionTrainer

ROOT = Path(__file__).resolve().parents[1]


def _forbid_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "is_available", "device_count", "current_device", "get_device_properties", "get_device_name",
        "set_per_process_memory_fraction", "memory_stats", "mem_get_info", "synchronize", "empty_cache",
    ):
        monkeypatch.setattr(torch.cuda, name, Mock(side_effect=AssertionError(f"CUDA {name} must not be called")))


def _tensor_free(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return False
    if isinstance(value, Mapping):
        return all(_tensor_free(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return all(_tensor_free(item) for item in value)
    return True


def _bare_trainer(batch_size: int = 4, world_size: int = 1) -> DgDetectionTrainer:
    trainer = DgDetectionTrainer.__new__(DgDetectionTrainer)
    trainer.batch_size, trainer.world_size, trainer.epoch = batch_size, world_size, 3
    return trainer


def _callback_model() -> SimpleNamespace:
    callbacks: dict[str, list[Any]] = {}
    return SimpleNamespace(callbacks=callbacks,
                           add_callback=lambda event, callback: callbacks.setdefault(event, []).append(callback))


def test_local_preset_inherits_schedule_and_augmentations() -> None:
    settings = train.load_training_settings(ROOT / "configs" / "train-rtx3080ti.yaml")
    assert settings["epochs"] == 200 and settings["imgsz"] == 640
    assert settings["batch"] == 4 and settings["nbs"] == 16 and settings["workers"] == 2
    assert settings["optimizer"] == "AdamW" and settings["lr0"] == .001
    assert settings["mosaic"] == .3 and settings["mixup"] == .05
    assert settings["cos_lr"] is True and settings["amp"] is True
    assert settings["dg_runtime"]["dcn_backend"] == "torchvision"
    assert settings["dg_runtime"]["cuda_memory_fraction"] == .85
    assert "extends" not in settings


def test_nested_preset_inheritance_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    loader = Mock(side_effect=[{"extends": "base.yaml", "batch": 4}, {"extends": "grandparent.yaml"}])
    monkeypatch.setattr(train, "load_yaml", loader)
    with pytest.raises(ValueError, match="one extends level"):
        train.load_training_settings("nested.yaml")
    assert loader.call_count == 2


@pytest.mark.parametrize("options,expected_nbs", [([], 16), (["--set", "nbs=32"], 32), (["--accumulate", "8"], 16)])
def test_cpu_entrypoint_keeps_runtime_out_of_ultralytics_kwargs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, options: list[str], expected_nbs: int,
) -> None:
    _forbid_cuda(monkeypatch)
    # Use the REAL select_device CPU branch: a wrong installed-helper signature
    # must fail here rather than be hidden by a permissive Mock.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--config", str(ROOT / "configs" / "train-rtx3080ti.yaml"),
        "--device", "cpu", "--no-tensorboard", "--batch", "2", "--epochs", "1",
        "--pretrained", "false", "--dcn-backend", "pytorch", *options,
    ])
    monkeypatch.setattr(train, "ensure_conda", Mock())
    monkeypatch.setattr(train, "setup_logging", Mock())
    monkeypatch.setattr(torch_utils, "init_seeds", Mock())
    dataset_path = tmp_path / "mock-dataset.yaml"
    monkeypatch.setattr(train, "resolve_data_config", lambda path: dataset_path)
    original_load_yaml = train.load_yaml
    monkeypatch.setattr(train, "load_yaml", lambda path: {"names": ["person", "cat", "dog"]}
                        if Path(path) == dataset_path else original_load_yaml(path))
    model = SimpleNamespace(
        model=SimpleNamespace(yaml={"dg": {"p2": True}}),
        overrides={"model": "mock-model.yaml"}, trainer=SimpleNamespace(save_dir=tmp_path), train=Mock(),
    )
    factory = Mock(return_value=model)
    monkeypatch.setattr(train, "build_model", factory)
    cleanup = Mock()
    logging_setup = Mock(return_value=cleanup)
    monkeypatch.setattr(train, "attach_logging", logging_setup)
    train.main()
    arguments = model.train.call_args.kwargs
    assert arguments["batch"] == 2 and arguments["nbs"] == expected_nbs
    assert arguments["workers"] == 2 and arguments["epochs"] == 1 and arguments["imgsz"] == 640
    assert arguments["trainer"] is DgDetectionTrainer and arguments["pretrained"] is False
    assert "dg_runtime" not in arguments and "tensorboard" not in arguments and "extends" not in arguments
    assert "cuda_memory_fraction" not in arguments and "cuda_debug" not in arguments
    assert "memory_log_interval" not in arguments and "dcn_backend" not in arguments
    assert factory.call_args.kwargs["backend"] == "pytorch"
    manifest = logging_setup.call_args.args[2]
    assert manifest["device"] == "cpu"
    assert manifest["dg_runtime"]["cuda_budget"]["status"] == "cpu_skipped"
    assert manifest["dg_runtime"]["dcn_backend"] == "pytorch"
    cleanup.assert_called_once_with()


@pytest.mark.parametrize("global_batch,world_size,incoming,mode,expected", [
    (4, 1, 8, "train", 8), (4, 1, 8, "val", 4), (8, 2, 8, "val", 4), (4, 1, 2, "val", 2),
])
def test_validation_loader_respects_training_per_device_budget(
    monkeypatch: pytest.MonkeyPatch, global_batch: int, world_size: int,
    incoming: int, mode: str, expected: int,
) -> None:
    trainer = _bare_trainer(global_batch, world_size)
    loader = Mock(return_value=object())
    monkeypatch.setattr(DetectionTrainer, "get_dataloader", loader)
    result = trainer.get_dataloader("local/images", batch_size=incoming, rank=-1, mode=mode)
    loader.assert_called_once_with("local/images", expected, -1, mode)
    assert result is loader.return_value


def test_batch_metadata_is_ready_before_preprocess_failure_and_holds_no_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_cuda(monkeypatch)
    trainer = _bare_trainer()
    batch = {"img": torch.zeros(2, 3, 16, 16, dtype=torch.uint8), "cls": torch.zeros(3, 1),
             "im_file": [Path("frames/a.png"), "frames/b.png"]}
    failure = RuntimeError("CUDA error: unknown error during preprocess")
    monkeypatch.setattr(DetectionTrainer, "preprocess_batch", Mock(side_effect=failure))
    with pytest.raises(RuntimeError) as caught:
        trainer.preprocess_batch(batch)
    assert caught.value is failure
    metadata = trainer.dg_last_batch
    assert metadata["phase"] == "train" and metadata["global_batch"] == 1 and metadata["epoch"] == 4
    assert metadata["input_shape_before_preprocess"] == [2, 3, 16, 16] and metadata["instances"] == 3
    assert metadata["image_files"] == [str(Path("frames/a.png")), "frames/b.png"]
    assert "input_shape" not in metadata and _tensor_free(metadata)


def test_preprocess_records_actual_resized_shape_without_retaining_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer = _bare_trainer()
    batch = {"img": torch.zeros(2, 3, 16, 16), "cls": torch.zeros(0, 1)}
    processed = {**batch, "img": torch.zeros(2, 3, 12, 12)}
    monkeypatch.setattr(DetectionTrainer, "preprocess_batch", Mock(return_value=processed))
    assert trainer.preprocess_batch(batch) is processed
    assert trainer.dg_last_batch["input_shape_before_preprocess"] == [2, 3, 16, 16]
    assert trainer.dg_last_batch["input_shape"] == [2, 3, 12, 12]
    assert trainer.dg_last_batch["instances"] == 0 and _tensor_free(trainer.dg_last_batch)


@pytest.mark.parametrize("method", ["validate", "final_eval"])
def test_validation_failure_does_not_report_a_stale_training_batch(
    monkeypatch: pytest.MonkeyPatch, method: str,
) -> None:
    _forbid_cuda(monkeypatch)
    trainer = _bare_trainer()
    trainer.test_loader = SimpleNamespace(batch_size=4)
    trainer.dg_last_batch = {"phase": "train", "image_files": ["training_frame.png"], "global_batch": 3105}
    failure = RuntimeError("CUDA error: unknown error during validation")
    monkeypatch.setattr(DetectionTrainer, method, Mock(side_effect=failure))
    with pytest.raises(RuntimeError) as caught:
        getattr(trainer, method)()
    assert caught.value is failure
    assert trainer.dg_last_batch["phase"] == "validation" and trainer.dg_last_batch["epoch"] == 4
    assert trainer.dg_last_batch["batch_size"] == 4 and "image_files" not in trainer.dg_last_batch
    assert "global_batch" not in trainer.dg_last_batch and _tensor_free(trainer.dg_last_batch)


def test_tensorboard_cleanup_cannot_replace_original_training_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _forbid_cuda(monkeypatch)
    writer = Mock()
    writer.close.side_effect = RuntimeError("simulated TensorBoard close failure")
    module = ModuleType("torch.utils.tensorboard")
    module.SummaryWriter = Mock(return_value=writer)
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", module)
    model = _callback_model()
    trainer = SimpleNamespace(save_dir=tmp_path, model=SimpleNamespace(), device=torch.device("cpu"),
                              args=SimpleNamespace(nbs=16, batch=4), batch_size=4, accumulate=4)
    original_handlers = {logging.getLogger(): list(logging.getLogger().handlers),
                         ULTRALYTICS_LOGGER: list(ULTRALYTICS_LOGGER.handlers)}
    try:
        cleanup = train.attach_logging(model, True, {"dg_runtime": {"memory_log_interval": 0}})
        model.callbacks["on_pretrain_routine_end"][0](trainer)
        failure = RuntimeError("CUDA error: unknown error in training")
        with pytest.raises(RuntimeError) as caught:
            try:
                raise failure
            finally:
                cleanup()
        assert caught.value is failure
        writer.close.assert_called_once_with()
        cleanup()  # cleanup remains idempotent after the failed close.
        writer.close.assert_called_once_with()
    finally:
        for logger, handlers in original_handlers.items():
            for handler in list(logger.handlers):
                if handler not in handlers:
                    logger.removeHandler(handler)
                    handler.close()
````

## train.py

````python
"""Train the detector using the existing Conda PyTorch/CUDA environment."""
from __future__ import annotations

import argparse
import importlib.metadata
import logging
import json
import os
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Callable

import torch
import yaml

from utils.common import ROOT, ensure_conda, load_yaml, resolve_data_config, resolve_path, setup_logging, write_json
from utils.cuda_diagnostics import configure_cuda_budget, cuda_memory_snapshot, write_training_failure
from utils.checkpoints import assert_checkpoint_resumable
from models.yolo11n_dg import ABLATIONS, DgDetectionTrainer, build_model, load_model

LOGGER = logging.getLogger("train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    for key in ("model", "pretrained", "data", "optimizer", "device", "project", "name"):
        parser.add_argument(f"--{key}", default=None)
    for key in ("epochs", "batch", "imgsz", "workers", "seed", "patience", "save-period"):
        parser.add_argument(f"--{key}", type=int, default=None)
    for key in ("lr0", "lrf", "weight-decay", "momentum", "warmup-epochs", "fraction"):
        parser.add_argument(f"--{key}", type=float, default=None)
    for key in ("amp", "cos-lr", "p2", "repconv", "dcnv3", "dyhead", "tensorboard"):
        parser.add_argument(f"--{key}", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--ablation", choices=list(ABLATIONS), default="full")
    parser.add_argument("--dcn-backend", choices=("auto", "official", "torchvision", "pytorch", "conv"),
                        help="conv explicitly trains the approximate static variant for deployment")
    parser.add_argument("--accumulate", type=int, help="Effective batch = physical batch * this value; warmup uses upstream ramp")
    parser.add_argument("--resume", metavar="LAST_PT")
    parser.add_argument("--resume-name", help="Fork resumed training into a new run name, preserving the source run")
    parser.add_argument("--dcn-debug-checks", action=argparse.BooleanOptionalAction, default=None,
                        help="Check DCNv3 sampling values without forcing all CUDA launches to be synchronous")
    parser.add_argument("--cuda-debug", action=argparse.BooleanOptionalAction, default=None,
                        help="Synchronous CUDA errors and DCNv3 numerical checks; slower diagnostic run")
    parser.add_argument("--cuda-memory-fraction", type=float,
                        help="Optional per-process allocator limit as a fraction of GPU memory, e.g. 0.85")
    parser.add_argument("--memory-log-interval", type=int,
                        help="Record cached CUDA memory counters every N training batches; 0 disables sampling")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=YAML_VALUE",
                        help="Additional Ultralytics options, e.g. --set mosaic=0.2 --set close_mosaic=10")
    parser.add_argument("--dry-run", action="store_true", help="Construct architecture and print configuration, no training")
    return parser.parse_args()


def load_training_settings(path: str | Path) -> dict[str, Any]:
    """A local hardware preset may extend the ordinary training defaults once."""
    settings = load_yaml(path)
    parent = settings.pop("extends", None)
    if parent is not None:
        base = load_yaml(parent)
        if "extends" in base:
            raise ValueError("Training presets support one extends level")
        base.update(settings)
        settings = base
    return settings


def attach_logging(model: Any, tensorboard: bool, manifest: dict) -> Callable[[], None]:
    writer: list[Any] = [None]

    def start(trainer: Any) -> None:
        logfile = trainer.save_dir / "training.log"
        file_handler = logging.FileHandler(logfile, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logging.getLogger().addHandler(file_handler)
        # Ultralytics logs on its own logger, so capture its epoch messages too.
        from ultralytics.utils import LOGGER as ultra_logger
        ultra_logger.addHandler(file_handler)
        manifest["effective_trainer_arguments"] = vars(trainer.args).copy()
        write_json(trainer.save_dir / "environment.json", manifest)
        if hasattr(trainer.model, "transfer_report"):
            write_json(trainer.save_dir / "pretrained_transfer.json", {
                "pretrained_source": manifest.get("pretrained_source"),
                "initial_pretrained_transfer": manifest.get("pretrained_transfer"),
                "trainer_model_reconstruction": trainer.model.transfer_report,
            })
        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            writer[0] = SummaryWriter(str(trainer.save_dir / "tensorboard"))
        LOGGER.info("Physical batch=%s; nominal batch=%s; accumulate=%s (warmup ramps from 1)",
                    trainer.batch_size, trainer.args.nbs, trainer.accumulate)
        record_memory(trainer, include_driver=True)

    def record_memory(trainer: Any, include_driver: bool = False) -> None:
        if trainer.device.type != "cuda":
            return
        snapshot = cuda_memory_snapshot(trainer.device.index or 0, include_driver=include_driver)
        snapshot.update(epoch=int(getattr(trainer, "epoch", 0)) + 1,
                        global_batch=int(getattr(trainer, "_dg_batch_counter", 0)),
                        recorded_at_unix=time.time())
        trainer.dg_last_memory = snapshot
        try:
            with (trainer.save_dir / "cuda_memory.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(snapshot, ensure_ascii=False, allow_nan=False) + "\n")
        except (OSError, ValueError):
            LOGGER.exception("Could not persist CUDA memory sample; training continues")

    def batch_end(trainer: Any) -> None:
        interval = manifest["dg_runtime"]["memory_log_interval"]
        count = int(getattr(trainer, "_dg_batch_counter", 0))
        if interval and (count == 1 or count % interval == 0):
            record_memory(trainer)

    def epoch(trainer: Any) -> None:
        if writer[0] is None:
            return
        values = dict(trainer.metrics)
        values.update(trainer.label_loss_items(trainer.tloss, prefix="train"))
        values.update(trainer.lr)
        for key, value in values.items():
            writer[0].add_scalar(key, float(value), trainer.epoch + 1)
        writer[0].flush()

    def end(trainer: Any) -> None:
        record_memory(trainer)
        if hasattr(trainer, "dg_last_memory"):
            try:
                write_json(trainer.save_dir / "cuda_memory_summary.json", trainer.dg_last_memory)
            except (OSError, ValueError):
                LOGGER.exception("Could not persist CUDA memory summary")
        close_writer()

    def close_writer() -> None:
        if writer[0]:
            try:
                writer[0].close()
            except Exception:
                LOGGER.exception("TensorBoard cleanup failed; preserving the training result or original exception")
            writer[0] = None

    # Scalar logging avoids a costly automatic TensorBoard graph trace of DCNv3.
    for event, callbacks in model.callbacks.items():
        model.callbacks[event] = [cb for cb in callbacks if "tensorboard" not in cb.__module__]
    model.add_callback("on_pretrain_routine_end", start)
    model.add_callback("on_train_batch_end", batch_end)
    model.add_callback("on_fit_epoch_end", epoch)
    model.add_callback("on_train_end", end)
    return close_writer


def main() -> None:
    args = parse_args()
    ensure_conda()
    setup_logging()
    settings = load_training_settings(args.config)
    training = dict(settings)
    runtime = training.pop("dg_runtime", {})
    if not isinstance(runtime, dict):
        raise ValueError("dg_runtime must be a mapping")
    runtime = dict(runtime)
    for key in ("dcn_backend", "cuda_debug", "cuda_memory_fraction", "memory_log_interval",
                "resume_name", "dcn_debug_checks"):
        value = getattr(args, key)
        if value is not None:
            runtime[key] = value
    runtime.setdefault("cuda_debug", False)
    runtime.setdefault("cuda_memory_fraction", None)
    runtime.setdefault("memory_log_interval", 0)
    runtime.setdefault("dcn_debug_checks", False)
    if not isinstance(runtime["memory_log_interval"], int) or runtime["memory_log_interval"] < 0:
        raise ValueError("memory_log_interval must be a nonnegative integer")
    if runtime["cuda_debug"]:
        # Set before the first CUDA operation, including seeding and model setup.
        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
        os.environ["DG_DCNV3_DEBUG"] = "1"
        LOGGER.warning("CUDA debugging enabled: synchronous execution and strict DCNv3 number checks")
    elif runtime["dcn_debug_checks"]:
        os.environ["DG_DCNV3_DEBUG"] = "1"
        LOGGER.info("DCNv3 finite-value checks enabled; CUDA launch blocking is unchanged")
    tensorboard = bool(training.pop("tensorboard", True))
    for key, value in vars(args).items():
        if key in training and value is not None:
            training[key] = value
    if args.tensorboard is not None:
        tensorboard = args.tensorboard
    for option in args.set:
        if "=" not in option:
            raise ValueError(f"Invalid override {option!r}; use KEY=VALUE")
        key, value = option.split("=", 1)
        if key in {"dg_runtime", "tensorboard", "extends"}:
            raise ValueError(f"--set {key} is reserved; use its dedicated CLI option or configuration field")
        training[key] = yaml.safe_load(value)
    if args.accumulate is not None:
        if args.accumulate < 1 or training["batch"] < 1:
            raise ValueError("--accumulate requires a positive integer batch and value")
        training["nbs"] = training["batch"] * args.accumulate
    elif args.batch is not None:
        # Keep the configured effective batch=16 when physical batch is reduced.
        training["nbs"] = max(int(training.get("nbs", 16)), args.batch)
    if args.resume:
        resume_overrides = dict(runtime.get("resume_overrides", {}))
        for key in ("amp", "lr0", "workers"):
            if getattr(args, key) is not None:
                resume_overrides[key] = getattr(args, key)
        if args.accumulate is not None:
            resume_overrides["nbs"] = training["nbs"]
        runtime["resume_overrides"] = resume_overrides
        # Raw CPU inspection precedes casts/fusion and CUDA initialization.
        resume_audit = assert_checkpoint_resumable(resolve_path(args.resume))
        LOGGER.info("Resume preflight passed: completed epochs=%s; checkpoint=%s",
                    resume_audit["completed_epochs"], args.resume)
    training["data"] = str(resolve_data_config(training["data"]))
    training["project"] = str(resolve_path(training["project"]))
    from ultralytics.utils.torch_utils import init_seeds, select_device
    # Select visibility before any properties query/allocator cap initializes CUDA.
    # Ultralytics remaps the chosen physical device(s) to logical cuda:0, cuda:1...
    selected_device = select_device(str(training["device"]), verbose=False)
    visible_devices = "cpu" if selected_device.type == "cpu" else ",".join(
        str(index) for index in range(len(str(training["device"]).replace("cuda:", "").split(","))))
    if runtime["cuda_memory_fraction"] is not None and "," in visible_devices:
        raise ValueError("--cuda-memory-fraction is supported for single-GPU training; DDP subprocess limits need separate configuration")
    runtime["cuda_budget"] = configure_cuda_budget(visible_devices, runtime["cuda_memory_fraction"])
    dataset = load_yaml(training["data"])
    # Seed before creating new DCN/DyHead/RepConv weights, not only inside Trainer.
    init_seeds(int(training.get("seed", 0)), deterministic=bool(training.get("deterministic", True)))
    pretrained = training.pop("pretrained", "yolo11n.pt")
    if str(pretrained).lower() in {"none", "false", "0"}:
        pretrained = False
    if args.resume:
        model = load_model(resolve_path(args.resume))
        training["resume"] = str(resolve_path(args.resume))
        LOGGER.info("Resume keeps the checkpoint architecture/backend and training state. "
                    "Explicit recovery overrides: %s; fork name: %s",
                    runtime.get("resume_overrides"), runtime.get("resume_name"))
    else:
        model = build_model(training["model"], ablation=args.ablation, nc=len(dataset["names"]),
                            p2=args.p2, repconv=args.repconv, dcnv3=args.dcnv3, dyhead=args.dyhead,
                            backend=runtime.get("dcn_backend"))
        if pretrained and not args.dry_run:
            asset = resolve_path(pretrained)
            model.load(str(asset) if asset.exists() else str(pretrained))
    training["model"] = str(model.overrides.get("model", training["model"]))
    training["pretrained"] = bool(pretrained)
    if args.name is None and args.ablation != "full":
        training["name"] = f"yolo11n_{args.ablation}"
    manifest = {
        "python": sys.version, "conda_prefix": sys.prefix, "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda, "ultralytics": importlib.metadata.version("ultralytics"),
        "device": torch.cuda.get_device_name(selected_device) if selected_device.type == "cuda" else "cpu",
        "ablation": args.ablation, "dg": model.model.yaml.get("dg"), "arguments": training,
        "dg_runtime": runtime,
        "pretrained_source": str(pretrained), "pretrained_transfer": getattr(model.model, "transfer_report", None),
    }
    LOGGER.info("Resolved training configuration:\n%s", yaml.safe_dump(training, sort_keys=False))
    if args.dry_run:
        LOGGER.info("Model ready: stride=%s params=%d", model.model.stride.tolist(),
                    sum(p.numel() for p in model.model.parameters()))
        return
    if tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("TensorBoard missing. Run scripts/setup_conda.ps1 -Install, or --no-tensorboard.") from exc
    close_writer = attach_logging(model, tensorboard, manifest)
    begin = time.perf_counter()
    try:
        trainer_factory = partial(DgDetectionTrainer, dg_runtime=runtime) if (
            runtime.get("resume_overrides") or runtime.get("resume_name")) else DgDetectionTrainer
        model.train(trainer=trainer_factory, **training)
    except (RuntimeError, FloatingPointError) as exc:
        trainer = getattr(model, "trainer", None)
        if trainer is not None:
            try:
                report = trainer.save_dir / "failure.json"
                write_training_failure(report, exc, arguments=manifest, trainer=trainer)
                LOGGER.error("Training stopped; original traceback and last batch metadata saved to %s", report)
            except Exception:
                LOGGER.exception("Could not write failure report; preserving the original training exception")
        if "out of memory" in str(exc).lower():
            batch = int(training.get("batch", 4))
            smaller = max(1, batch // 2)
            accumulate = max(1, round(int(training.get("nbs", 16)) / smaller))
            LOGGER.error("CUDA OOM: start a fresh process with --batch %d --accumulate %d. "
                         "If needed, also reduce --imgsz 512. Keep a new --name for this run.", smaller, accumulate)
        elif isinstance(exc, FloatingPointError):
            LOGGER.error("A finite-value guard stopped training. Inspect failure.json for the affected tensor "
                         "and execution phase; existing valid checkpoints were preserved.")
        elif "cuda" in str(exc).lower():
            LOGGER.error("CUDA execution failed; stop this process. Use a fresh run with the 12 GiB preset "
                         "or --cuda-debug to locate the original kernel. See docs/cuda_training_failure.md.")
        raise
    finally:
        close_writer()
    LOGGER.info("Training finished after %.1fs; artifacts at %s", time.perf_counter() - begin, model.trainer.save_dir)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError, FloatingPointError) as error:
        LOGGER.exception("%s", error)
        raise SystemExit(1) from error
````

## utils/__init__.py

````python
"""Dataset, evaluation, logging and SAM2 prompt utilities."""
````

## utils/box_prompt.py

````python
"""Original-image pixel boxes for a separately initialized SAM2 predictor.

SAM2 is deliberately optional: this file neither imports nor trains it.
"""
from __future__ import annotations

from typing import Any, Protocol

import numpy as np


class ImagePredictor(Protocol):
    """Subset of the SAM2ImagePredictor API used by this integration."""

    def predict(self, **kwargs: Any) -> tuple[Any, Any, Any]: ...


def boxes_to_sam2_prompts(
    boxes_xyxy: Any,
    image_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Return contiguous float32 ``[N,4]`` XYXY boxes in image pixels.

    ``image_shape`` is ``(height, width)``. Coordinates are clipped to its
    boundary when given. There is no normalization or letterbox transform:
    Ultralytics Results.boxes.xyxy already refers to the original image.
    """
    if hasattr(boxes_xyxy, "detach"):
        boxes_xyxy = boxes_xyxy.detach().cpu().numpy()
    boxes = np.asarray(boxes_xyxy, dtype=np.float32)
    if boxes.size == 0:
        return np.empty((0, 4), dtype=np.float32)
    if boxes.ndim == 1 and boxes.shape[0] == 4:
        boxes = boxes.reshape(1, 4)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"Expected [N, 4] xyxy boxes, received {boxes.shape}.")
    if not np.isfinite(boxes).all():
        raise ValueError("Box coordinates must be finite.")
    boxes = boxes.copy()
    if image_shape is not None:
        height, width = image_shape
        if height <= 0 or width <= 0:
            raise ValueError("Image height and width must be positive.")
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)
    if np.any(boxes[:, 2] <= boxes[:, 0]) or np.any(boxes[:, 3] <= boxes[:, 1]):
        raise ValueError("Every box must have x2 > x1 and y2 > y1 after clipping.")
    return np.ascontiguousarray(boxes)


def result_to_prompt_record(result: Any, frame_index: int = 0) -> dict[str, Any]:
    """Serialize one Ultralytics Results instance without GPU tensors."""
    height, width = map(int, result.orig_shape)
    if result.boxes is None or len(result.boxes) == 0:
        boxes = np.empty((0, 4), dtype=np.float32)
        classes: list[int] = []
        confidences: list[float] = []
    else:
        boxes = boxes_to_sam2_prompts(result.boxes.xyxy, (height, width))
        classes = [int(value) for value in result.boxes.cls.detach().cpu().tolist()]
        confidences = result.boxes.conf.detach().cpu().tolist()
    names = result.names
    return {
        "source": str(result.path),
        "frame_index": int(frame_index),
        "image_shape": [height, width],
        "coordinate_format": "xyxy_original_pixels",
        "boxes": boxes.tolist(),
        "class_ids": classes,
        "class_names": [str(names[index]) for index in classes],
        "confidence": [float(value) for value in confidences],
        "sam2_prompts": {"boxes": boxes.tolist()},
    }


def predict_sam2_from_boxes(
    predictor: ImagePredictor,
    boxes_xyxy: Any,
    image_shape: tuple[int, int] | None = None,
    multimask_output: bool = False,
) -> list[dict[str, Any]]:
    """Predict masks per object after the caller has used ``set_image(rgb)``.

    A per-box call avoids assuming the optional SAM2 version supports batched
    boxes. The caller owns image embedding lifetime and SAM2 initialization.
    """
    prompts = boxes_to_sam2_prompts(boxes_xyxy, image_shape)
    predictions: list[dict[str, Any]] = []
    for box in prompts:
        masks, scores, logits = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=box,
            multimask_output=multimask_output,
        )
        predictions.append({"box": box, "masks": masks, "scores": scores, "logits": logits})
    return predictions
````

## utils/checkpoints.py

````python
"""Read-only audits of raw checkpoint tensors before model conversion or fusion.

Ultralytics checkpoints pickle modules and may contain an FP16 EMA even when
training ran with FP32 buffers. Reading through YOLO helpers can cast or mutate
that source. This module uses direct CPU torch.load and inspects raw parameters,
buffers and optimizer state; it never constructs a model or invokes CUDA.
"""
from __future__ import annotations

import gc
import json
import math
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import torch
from torch import Tensor, nn

FP16_MAX = float(torch.finfo(torch.float16).max)


class CheckpointAuditError(RuntimeError):
    """A raw checkpoint is unsafe or incomplete for training resume."""


def tensor_statistics(tensor: Tensor, name: str, kind: str) -> dict[str, Any]:
    """Compute statistics on the stored CPU dtype; no cast precedes finite checks."""
    report: dict[str, Any] = {
        "name": name, "kind": kind, "dtype": str(tensor.dtype), "shape": list(tensor.shape),
        "numel": tensor.numel(), "device": str(tensor.device), "requires_grad": tensor.requires_grad,
    }
    if tensor.device.type != "cpu":
        report.update({"valid": False, "error": "Audit accepts only tensors loaded directly onto CPU."})
        return report
    if tensor.is_quantized or tensor.is_complex():
        report.update({"valid": False, "error": "Quantized/complex raw tensors require a dedicated audit; no implicit conversion performed."})
        return report
    try:
        values = tensor.detach()
        if values.layout != torch.strided:
            values = values.to_dense()  # Preserve dtype and inspect zeros as well as sparse values.
        values = values.reshape(-1)
        finite = torch.isfinite(values)
        nan = int(torch.isnan(values).sum().item())
        posinf = int(torch.isposinf(values).sum().item())
        neginf = int(torch.isneginf(values).sum().item())
        finite_values = values[finite]
        finite_count = int(finite.sum().item())
        if finite_count:
            finite_min = finite_values.min().item()
            finite_max = finite_values.max().item()
            # Python absolute values avoid overflowing int64 abs(-2**63).
            finite_abs_max = max(abs(finite_min), abs(finite_max))
        else:
            finite_min = finite_max = finite_abs_max = None
        if values.is_floating_point():
            overflow = int((finite_values.abs() > FP16_MAX).sum().item())
            fp16_representable: bool | None = nan + posinf + neginf == 0 and overflow == 0
        else:
            # Module.half() preserves integer/bool buffers such as num_batches_tracked.
            overflow, fp16_representable = 0, None
        report.update({
            "valid": nan + posinf + neginf == 0, "nan": nan, "posinf": posinf, "neginf": neginf,
            "finite_count": finite_count, "finite_min": finite_min, "finite_max": finite_max,
            "finite_abs_max": finite_abs_max, "fp16_finite_overflow_count": overflow,
            "fp16_representable": fp16_representable,
        })
    except Exception as error:
        report.update({"valid": False, "error": f"{type(error).__name__}: {error}"})
    return report


def _nested_tensors(value: Any, prefix: str, kind: str) -> Iterator[tuple[str, str, Tensor]]:
    if isinstance(value, Tensor):
        yield prefix, kind, value
    elif isinstance(value, Mapping):
        for key, child in value.items():
            yield from _nested_tensors(child, f"{prefix}.{key}", kind)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from _nested_tensors(child, f"{prefix}[{index}]", kind)


def _model_tensors(value: Any, prefix: str) -> Iterator[tuple[str, str, Tensor]]:
    if isinstance(value, nn.Module):
        for name, parameter in value.named_parameters(remove_duplicate=False):
            yield f"{prefix}.{name}", "parameter", parameter
            if parameter.grad is not None:
                yield f"{prefix}.{name}.grad", "gradient", parameter.grad
        # Include non-persistent buffers too: pickled modules retain them and use
        # them during forward, even if they do not appear in state_dict().
        for name, buffer in value.named_buffers(remove_duplicate=False):
            yield f"{prefix}.{name}", "buffer", buffer
    elif isinstance(value, Mapping):
        yield from _nested_tensors(value, prefix, "state_tensor")
    elif value is not None and isinstance(getattr(value, "ema", None), nn.Module):
        yield from _model_tensors(value.ema, f"{prefix}.ema")


def _nonfinite_scalars(value: Any, prefix: str) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    if isinstance(value, float) and not math.isfinite(value):
        found.append({"name": prefix, "value": str(value)})
    elif isinstance(value, Mapping):
        for key, child in value.items():
            found.extend(_nonfinite_scalars(child, f"{prefix}.{key}"))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            found.extend(_nonfinite_scalars(child, f"{prefix}[{index}]"))
    return found


def _audit_section(records: Iterable[tuple[str, str, Tensor]], *, present: bool) -> dict[str, Any]:
    tensors = [tensor_statistics(tensor, name, kind) for name, kind, tensor in records]
    invalid = [value["name"] for value in tensors if not value["valid"]]
    dtype_counts = Counter(value["dtype"] for value in tensors)
    return {
        "present": present, "tensor_count": len(tensors), "elements": sum(value["numel"] for value in tensors),
        "parameter_tensors": sum(value["kind"] == "parameter" for value in tensors),
        "buffer_tensors": sum(value["kind"] == "buffer" for value in tensors),
        "gradient_tensors": sum(value["kind"] == "gradient" for value in tensors),
        "dtype_counts": dict(dtype_counts), "valid": not invalid,
        "nan": sum(value.get("nan", 0) for value in tensors),
        "posinf": sum(value.get("posinf", 0) for value in tensors),
        "neginf": sum(value.get("neginf", 0) for value in tensors),
        "fp16_finite_overflow_count": sum(value.get("fp16_finite_overflow_count", 0) for value in tensors),
        "fp16_overflow_tensors": [value["name"] for value in tensors if value.get("fp16_finite_overflow_count", 0)],
        "invalid_tensors": invalid, "tensors": tensors,
    }


def _scalar_metadata(value: Any) -> Any:
    if isinstance(value, Tensor) and value.device.type == "cpu" and value.numel() == 1:
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    return str(type(value).__name__)


def audit_raw_checkpoint(checkpoint: Any, *, source: str | Path = "<memory>") -> dict[str, Any]:
    """Inspect an already CPU-loaded raw checkpoint; useful for save/resume guards."""
    if isinstance(checkpoint, nn.Module):
        checkpoint = {"model": checkpoint, "ema": None, "optimizer": None, "epoch": -1}
    if not isinstance(checkpoint, Mapping):
        raise CheckpointAuditError("Raw checkpoint must be a mapping or an nn.Module.")
    model, ema, optimizer = checkpoint.get("model"), checkpoint.get("ema"), checkpoint.get("optimizer")
    report: dict[str, Any] = {
        "source": str(source), "loaded": True, "inspection": "direct CPU raw tensors, before float casts or model fusion",
        "metadata": {key: _scalar_metadata(checkpoint.get(key)) for key in ("epoch", "date", "version", "updates", "best_fitness")},
        "model": _audit_section(_model_tensors(model, "model"), present=model is not None),
        "ema": _audit_section(_model_tensors(ema, "ema"), present=ema is not None),
        "optimizer": _audit_section(_nested_tensors(optimizer, "optimizer", "optimizer_tensor"), present=optimizer is not None),
        "scaler": _audit_section(_nested_tensors(checkpoint.get("scaler"), "scaler", "scaler_tensor"), present=checkpoint.get("scaler") is not None),
    }
    for name, value in (("optimizer", optimizer), ("scaler", checkpoint.get("scaler"))):
        scalars = _nonfinite_scalars(value, name)
        report[name]["nonfinite_scalars"] = scalars
        report[name]["valid"] &= not scalars
    epoch = checkpoint.get("epoch")
    if isinstance(epoch, Tensor) and epoch.device.type == "cpu" and epoch.numel() == 1:
        epoch = epoch.item()
    epoch_valid = isinstance(epoch, int) and not isinstance(epoch, bool) and epoch >= 0
    report["epoch"] = epoch if isinstance(epoch, int) and not isinstance(epoch, bool) else None
    report["epoch_human"] = epoch + 1 if epoch_valid else None
    report["completed_epochs"] = epoch + 1 if epoch_valid else None
    weights_present = report["model"]["elements"] + report["ema"]["elements"] > 0
    report["weights_valid"] = weights_present and report["model"]["valid"] and report["ema"]["valid"]
    optimizer_unstripped = (
        isinstance(optimizer, Mapping) and isinstance(optimizer.get("state"), Mapping)
        and isinstance(optimizer.get("param_groups"), (list, tuple)) and len(optimizer["param_groups"]) > 0
    )
    report["optimizer_unstripped"] = optimizer_unstripped
    report["resume_valid"] = (
        report["weights_valid"] and epoch_valid and optimizer_unstripped
        and report["optimizer"]["valid"] and report["scaler"]["valid"]
    )
    reasons: list[str] = []
    if not weights_present:
        reasons.append("No tensor parameters/buffers were found in raw model or EMA.")
    for section in ("model", "ema", "optimizer", "scaler"):
        if not report[section]["valid"]:
            reasons.append(f"{section} contains non-finite or unauditable tensors/scalars.")
    if not epoch_valid:
        reasons.append("No nonnegative saved epoch: the checkpoint may have been stripped for deployment.")
    if not optimizer_unstripped:
        reasons.append("Optimizer state/param_groups are absent or stripped; this is not a full training-resume checkpoint.")
    report["resume_rejection_reasons"] = reasons
    report["fp16_note"] = (
        "Finite floating values above 65504 lie outside the finite FP16 range and may overflow during half serialization. "
        "Existing FP16 +/-Inf values are already lost; casting them to FP32 cannot recover their original values. "
        "FP32 overflow warnings alone do not make an otherwise finite raw checkpoint invalid for FP32 resume."
    )
    return report


def audit_checkpoint(path: str | Path, *, register_custom_modules: bool = True) -> dict[str, Any]:
    """Load and audit one trusted local checkpoint on CPU without modifying it."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    if register_custom_modules:
        from models.yolo11n_dg import register_modules

        register_modules()
    metadata = {"bytes": path.stat().st_size, "modified_at_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()}
    checkpoint = None
    try:
        # weights_only=False is required for the trusted nn.Module payloads saved
        # by Ultralytics. Never route this through load_model/load_checkpoint.
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        report = audit_raw_checkpoint(checkpoint, source=path)
        report["file"] = metadata
        return report
    finally:
        del checkpoint
        gc.collect()


def assert_checkpoint_resumable(
    path: str | Path, *, register_custom_modules: bool = True, require_fp16_representable: bool = False,
) -> dict[str, Any]:
    """Preflight resume using raw weights, buffers and optimizer values."""
    report = audit_checkpoint(path, register_custom_modules=register_custom_modules)
    if not report["resume_valid"]:
        failures = []
        for name in ("model", "ema", "optimizer", "scaler"):
            failures.extend(report[name]["invalid_tensors"][:5])
        detail = "; ".join(report["resume_rejection_reasons"])
        if failures:
            detail += "; affected tensors: " + ", ".join(failures)
        raise CheckpointAuditError(f"Refusing unsafe checkpoint resume from {report['source']}: {detail}")
    if require_fp16_representable:
        overflow = sum(report[name]["fp16_finite_overflow_count"] for name in ("model", "ema", "optimizer"))
        if overflow:
            raise CheckpointAuditError(f"Raw checkpoint has {overflow} finite values outside FP16 range; preserve FP32 serialization instead of casting to half.")
    return report


def discover_checkpoints(run: str | Path, *, max_files: int = 16) -> list[Path]:
    """Bounded discovery of run weights plus explicitly named resume backups."""
    run = Path(run).expanduser().resolve()
    if not run.is_dir():
        raise FileNotFoundError(f"Training run directory not found: {run}")
    if max_files < 1:
        raise ValueError("max_files must be positive.")
    weight_dir = run / "weights" if (run / "weights").is_dir() else run
    paths = set(weight_dir.glob("*.pt"))
    backup_dir = run / "resume_backups"
    if backup_dir.is_dir():
        paths.update(backup_dir.rglob("*.pt"))
    # Bound deserialization work; choose the newest files, then use path ordering
    # for a deterministic report. Candidate epochs come from raw metadata.
    selected = sorted(paths, key=lambda path: (path.stat().st_mtime_ns, str(path)), reverse=True)[:max_files]
    return sorted((path.resolve() for path in selected), key=lambda path: str(path).lower())


def audit_checkpoints(paths: Iterable[str | Path], *, register_custom_modules: bool = True) -> dict[str, Any]:
    """Audit a bounded explicit list and select the latest safe saved epoch."""
    reports: list[dict[str, Any]] = []
    for path in paths:
        source = str(Path(path).expanduser().resolve())
        try:
            report = audit_checkpoint(source, register_custom_modules=register_custom_modules)
        except Exception as error:
            report = {"source": source, "loaded": False, "weights_valid": False, "resume_valid": False,
                      "error": f"{type(error).__name__}: {error}", "resume_rejection_reasons": ["Raw CPU checkpoint loading/audit failed."]}
        reports.append(report)
    valid = [report for report in reports if report.get("resume_valid")]
    candidate = max(valid, key=lambda report: (report["epoch"], report["file"]["modified_at_utc"], report["source"])) if valid else None
    return {
        "schema_version": 1, "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": reports, "file_count": len(reports), "valid_resume_files": len(valid),
        "resume_candidate": ({"path": candidate["source"], "epoch": candidate["epoch"], "epoch_human": candidate["epoch_human"],
                              "optimizer_unstripped": True} if candidate else None),
        "policy": "Candidate requires finite raw model/EMA parameters and buffers, finite optimizer/scaler, a saved nonnegative epoch and unstripped optimizer. No GPU access or checkpoint mutation.",
    }


def write_audit_report(path: str | Path, report: Mapping[str, Any]) -> Path:
    """Atomically replace the JSON report while leaving every checkpoint untouched."""
    target = Path(path).expanduser().resolve()
    if target.suffix.lower() != ".json":
        raise ValueError("Checkpoint audit output must be a .json report, never a checkpoint path.")
    sources = [item.get("source") for item in report.get("files", []) if isinstance(item, Mapping)]
    if report.get("source"):
        sources.append(report["source"])
    if any(Path(source).expanduser().resolve() == target for source in sources if source):
        raise ValueError("Audit output must not overwrite a source checkpoint.")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=target.parent,
                                         prefix=f".{target.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        return target
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
````

## utils/common.py

````python
"""Common entrypoint helpers. Paths are resolved relative to the project."""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
# Disable dependency auto-install before importing Ultralytics. Preserve CUDA stack.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
(ROOT / ".ultralytics").mkdir(parents=True, exist_ok=True)


def resolve_path(path: str | Path) -> Path:
    value = Path(path).expanduser()
    if value.is_absolute():
        return value
    if value.exists():
        return value.resolve()
    return (ROOT / value).resolve()


def load_yaml(path: str | Path) -> dict[str, Any]:
    target = resolve_path(path)
    with target.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping: {target}")
    return data


def ensure_conda() -> None:
    """Accept activated Conda or conda run; reject an unrelated Python install."""
    if not (Path(sys.prefix) / "conda-meta").is_dir():
        raise RuntimeError("Use the existing Conda environment: conda run -n yolov11 python ...")
    if sys.version_info < (3, 10):
        raise RuntimeError("Python 3.10+ is required; use the existing yolov11 Conda environment.")


def setup_logging(logfile: str | Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if logfile:
        target = resolve_path(logfile)
        target.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(target, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=handlers, force=True)


def resolve_data_config(path: str | Path) -> Path:
    """Materialize an absolute-path dataset config without editing the dataset."""
    source = resolve_path(path)
    data = load_yaml(source)
    declared = Path(str(data.get("path", "."))).expanduser()
    if declared.is_absolute():
        dataset_root = declared
    else:
        dataset_root = (source.parent / declared).resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}. Fix path in {source}.")
    names = data.get("names")
    if not isinstance(names, (dict, list)) or not names:
        raise ValueError("data.yaml must explicitly contain nonempty names.")
    if isinstance(names, dict) and sorted(int(k) for k in names) != list(range(len(names))):
        raise ValueError("Class IDs must be contiguous starting at zero.")
    if data.get("nc", len(names)) != len(names):
        raise ValueError("nc must equal the number of class names.")
    data["path"] = dataset_root.as_posix()
    data["nc"] = len(names)
    # Ultralytics can execute a YAML download block. This project expects local data.
    data.pop("download", None)
    out = ROOT / ".cache" / "data" / f"{source.stem}-{abs_hash(source)}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def abs_hash(path: Path) -> str:
    import hashlib
    return hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:10]


def write_json(path: str | Path, data: Any) -> None:
    target = resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
````

## utils/cuda_diagnostics.py

````python
"""CUDA allocation limits and failure reports that preserve the original error.

The failure writer never queries CUDA. A fatal CUDA error can invalidate the
context, so training callbacks must capture allocator/batch metadata beforehand.
No CUDA/PyTorch version or machine-wide configuration is changed here.
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
import traceback
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any, Mapping

import torch

GIB = 1024 ** 3


def _parse_devices(device: str | int) -> list[int]:
    """Parse explicit logical CUDA indices without touching the CUDA runtime."""
    if isinstance(device, bool):
        raise ValueError("A CUDA device index must be an integer, not a boolean.")
    if isinstance(device, int):
        if device < 0:
            raise ValueError("CUDA device indices must be nonnegative logical indices.")
        return [device]
    if not isinstance(device, str):
        raise ValueError("Device must be 'cpu', '0', '0,1', or 'cuda:0'.")
    value = device.strip().lower()
    if value == "cpu":
        return []
    if not value:
        raise ValueError("An explicit CUDA index or 'cpu' is required; empty/automatic devices are unsupported.")
    indices: list[int] = []
    for token in value.split(","):
        token = token.strip()
        if not re.fullmatch(r"(?:cuda:)?\d+", token):
            raise ValueError(f"Invalid CUDA device {token!r}; use nonnegative logical indices such as '0,1' or 'cuda:0'.")
        indices.append(int(token.removeprefix("cuda:")))
    if len(indices) != len(set(indices)):
        raise ValueError("CUDA device indices must be unique.")
    return indices


def _validate_fraction(fraction: float | None) -> float | None:
    if fraction is None:
        return None
    if isinstance(fraction, bool) or not isinstance(fraction, Real):
        raise ValueError("CUDA memory fraction must be a finite number in (0, 1].")
    value = float(fraction)
    if not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError("CUDA memory fraction must be a finite number in (0, 1].")
    return value


def configure_cuda_budget(device: str, fraction: float | None) -> dict[str, Any]:
    """Apply a PyTorch allocator cap to each requested logical CUDA device.

    ``None`` leaves the allocator limit unchanged. CPU requests perform no CUDA
    calls. Indices refer to devices visible to this process after any existing
    CUDA_VISIBLE_DEVICES filtering; no environment variable is modified.
    """
    limit = _validate_fraction(fraction)
    indices = _parse_devices(device)
    report: dict[str, Any] = {
        "requested_device": device, "fraction": limit, "configured": False, "devices": [],
        "scope": "PyTorch allocator in this process; device indices are logical visible indices",
    }
    if not indices:
        report["status"] = "cpu_skipped"
        return report
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA memory budget requested but CUDA is unavailable in the existing PyTorch environment.")
    visible_count = torch.cuda.device_count()
    invalid = [index for index in indices if index >= visible_count]
    if invalid:
        raise ValueError(f"CUDA logical device indices {invalid} are unavailable; this process sees {visible_count} CUDA device(s).")
    # Validate every index and inspect every device before changing any cap.
    for index in indices:
        properties = torch.cuda.get_device_properties(index)
        total = int(properties.total_memory)
        cap = int(total * limit) if limit is not None else None
        report["devices"].append({
            "index": index, "name": str(properties.name), "total_bytes": total, "total_gib": total / GIB,
            "cap_bytes": cap, "cap_gib": cap / GIB if cap is not None else None,
        })
    if limit is not None:
        for index in indices:
            torch.cuda.set_per_process_memory_fraction(limit, device=index)
        report["configured"] = True
    report["status"] = "configured" if limit is not None else "unchanged"
    report["note"] = "The cap limits PyTorch allocator allocations; other processes and CUDA library allocations are not reserved or controlled."
    return report


def cuda_memory_snapshot(device: int | str = 0, include_driver: bool = False) -> dict[str, Any]:
    """Read cached allocator statistics without synchronization.

    The default calls only ``memory_stats`` with an explicit index: it avoids
    driver memory queries, CUDA availability checks and current-device queries.
    ``include_driver=True`` additionally calls mem_get_info, suitable only before
    a failure while the context is healthy. Errors become data in the snapshot.
    """
    snapshot: dict[str, Any] = {"device": device, "driver_requested": include_driver, "driver_queried": False, "errors": []}
    try:
        indices = _parse_devices(device)
        if not indices:
            snapshot["status"] = "cpu_skipped"
            return snapshot
        if len(indices) != 1:
            raise ValueError("A memory snapshot requires one logical CUDA device index.")
        index = indices[0]
        snapshot["device_index"] = index
    except (ValueError, TypeError) as error:
        snapshot["status"] = "invalid_device"
        snapshot["errors"].append({"operation": "parse_device", "type": type(error).__name__, "message": str(error)})
        return snapshot
    statistics: Mapping[str, Any] = {}
    try:
        statistics = torch.cuda.memory_stats(index)
        snapshot["status"] = "ok" if statistics else "uninitialized_or_no_allocator_stats"
        for name, key in {
            "allocated": "allocated_bytes.all.current", "reserved": "reserved_bytes.all.current",
            "peak_allocated": "allocated_bytes.all.peak", "peak_reserved": "reserved_bytes.all.peak",
        }.items():
            value = int(statistics.get(key, 0))
            snapshot[f"{name}_bytes"] = value
            snapshot[f"{name}_gib"] = value / GIB
        snapshot["num_ooms"] = int(statistics.get("num_ooms", 0))
        snapshot["num_alloc_retries"] = int(statistics.get("num_alloc_retries", 0))
    except Exception as error:
        # A corrupted context must not prevent preservation of the original failure.
        snapshot["status"] = "allocator_stats_error"
        snapshot["errors"].append({"operation": "memory_stats", "type": type(error).__name__, "message": str(error)})
    if include_driver:
        try:
            free, total = torch.cuda.mem_get_info(index)
            snapshot.update({
                "driver_queried": True, "driver_free_bytes": int(free), "driver_free_gib": int(free) / GIB,
                "driver_total_bytes": int(total), "driver_total_gib": int(total) / GIB,
            })
        except Exception as error:
            snapshot["errors"].append({"operation": "mem_get_info", "type": type(error).__name__, "message": str(error)})
    return snapshot


def _json_metadata(value: Any, *, depth: int = 0) -> Any:
    """Serialize metadata without reading tensor values or invoking object repr."""
    if depth > 20:
        return {"type": type(value).__name__, "note": "metadata nesting limit reached"}
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        # These are host-side Tensor metadata properties, including for CUDA tensors.
        return {"type": "tensor", "shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device), "values": "not_read"}
    if isinstance(value, Mapping):
        return {
            (str(key) if isinstance(key, (str, bool, int, float, Path)) else f"<{type(key).__name__}>"):
            _json_metadata(item, depth=depth + 1) for key, item in value.items()
        }
    if isinstance(value, (tuple, list, set)):
        return [_json_metadata(item, depth=depth + 1) for item in value]
    return {"type": f"{type(value).__module__}.{type(value).__name__}", "values": "not_read"}


def _trainer_attribute(trainer: Any, name: str) -> Any:
    if trainer is None:
        return None
    try:
        return getattr(trainer, name, None)
    except Exception as error:
        return {"attribute_error": type(error).__name__}


def write_training_failure(
    path: str | Path, exc: BaseException, arguments: dict[str, Any], trainer: Any = None,
    cached_memory: Any = None,
) -> Path:
    """Atomically persist original exception and previously cached training metadata.

    This function performs CPU/file operations only. It never calls any CUDA
    diagnostics API or materializes tensor values, so it can run after fatal
    device errors without replacing the original traceback with another error.
    """
    destination = Path(path).expanduser().resolve()
    trainer_memory = _trainer_attribute(trainer, "dg_last_memory")
    if trainer_memory is None:
        trainer_memory = _trainer_attribute(trainer, "_dg_last_memory")
    last_batch = _trainer_attribute(trainer, "dg_last_batch")
    if last_batch is None:
        last_batch = _trainer_attribute(trainer, "_dg_last_batch")
    report: dict[str, Any] = {
        "schema_version": 1, "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "exception": {"type": type(exc).__name__, "qualified_type": f"{type(exc).__module__}.{type(exc).__name__}", "message": str(exc)},
        "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
        "arguments": _json_metadata(arguments),
        "last_batch": _json_metadata(last_batch),
        "cached_cuda_memory": _json_metadata(trainer_memory if trainer_memory is not None else cached_memory),
        "trainer_cached_cuda_memory": _json_metadata(trainer_memory),
        "provided_cached_cuda_memory": _json_metadata(cached_memory),
        "trainer": {name: _json_metadata(_trainer_attribute(trainer, name)) for name in (
            "epoch", "start_epoch", "epochs", "batch_size", "world_size", "rank", "save_dir", "last", "best", "best_fitness",
        )},
        "diagnostic_policy": "Only previously cached host metadata is written. No CUDA call, synchronization or tensor-value transfer occurs after failure.",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", prefix=f".{destination.name}.", suffix=".tmp",
            dir=destination.parent, delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        return destination
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
````

## utils/data.py

````python
"""Dataset paths, strict YOLO detection labels, and read-only dataset auditing."""
from __future__ import annotations

import json
import logging
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml

LOGGER = logging.getLogger(__name__)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def normalize_names(value: Sequence[str] | Mapping[Any, str]) -> list[str]:
    """Require contiguous zero-based class IDs; never guess or reorder class labels."""
    if isinstance(value, Mapping):
        indexed = {int(key): str(name) for key, name in value.items()}
        if sorted(indexed) != list(range(len(indexed))):
            raise ValueError("Class IDs in names must be contiguous and start at 0.")
        names = [indexed[index] for index in range(len(indexed))]
    elif isinstance(value, (list, tuple)):
        names = [str(name) for name in value]
    else:
        raise ValueError("Dataset YAML must explicitly define names as a list or integer-keyed mapping.")
    if not names or any(not name.strip() for name in names) or len(set(names)) != len(names):
        raise ValueError("Class names must be nonempty and unique.")
    return names


@dataclass(frozen=True)
class DatasetSpec:
    yaml_path: Path
    root: Path
    names: tuple[str, ...]
    splits: dict[str, str | list[str]]

    @property
    def nc(self) -> int:
        return len(self.names)


def load_data_yaml(path: str | Path) -> DatasetSpec:
    yaml_path = Path(path).expanduser().resolve()
    with yaml_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid dataset YAML: {yaml_path}")
    root = Path(str(raw.get("path", "."))).expanduser()
    if not root.is_absolute():
        root = yaml_path.parent / root
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset root does not exist: {root}. Set path to the local dataset directory; "
            "copied Linux paths are not portable to Windows."
        )
    names = tuple(normalize_names(raw.get("names")))
    if "nc" in raw and int(raw["nc"]) != len(names):
        raise ValueError("Dataset nc disagrees with the explicit names mapping.")
    splits = {key: raw[key] for key in ("train", "val", "test") if key in raw and raw[key] is not None}
    return DatasetSpec(yaml_path, root, names, splits)


def resolve_images(spec: DatasetSpec, split: str = "val") -> list[Path]:
    """Resolve directories or image-list files with deterministic ordering."""
    if split not in spec.splits:
        raise ValueError(f"Dataset YAML does not define split {split!r}.")
    entries = spec.splits[split]
    entries = entries if isinstance(entries, list) else [entries]
    images: list[Path] = []
    for entry in entries:
        path = Path(str(entry)).expanduser()
        if not path.is_absolute():
            path = spec.root / path
        if path.is_dir():
            images.extend(file.resolve() for file in path.rglob("*") if file.suffix.lower() in IMAGE_SUFFIXES)
        elif path.is_file() and path.suffix.lower() == ".txt":
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if not line:
                    continue
                image_path = Path(line)
                if not image_path.is_absolute():
                    # Ultralytics interprets './' relative to the list file, other paths relative to cwd.
                    # Prefer list-file relative paths; support dataset-root-relative manifests as well.
                    local = path.parent / image_path
                    image_path = local if local.exists() else spec.root / image_path
                images.append(image_path.resolve())
        elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            images.append(path.resolve())
        else:
            raise FileNotFoundError(f"Invalid dataset split entry: {path}")
    images = sorted(set(images), key=lambda item: item.as_posix())
    if not images:
        raise ValueError(f"No images found for {split}: {spec.yaml_path}")
    for path in images:
        if not path.is_file():
            raise FileNotFoundError(f"Missing listed image: {path}")
    return images


def image_to_label_path(image_path: str | Path) -> Path:
    """Mirror the last /images/ component as /labels/, as YOLO does."""
    path = Path(image_path)
    parts = list(path.parts)
    indices = [index for index, part in enumerate(parts) if part.lower() == "images"]
    if not indices:
        raise ValueError(f"Image path must contain an images directory: {path}")
    parts[indices[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_yolo_labels(path: str | Path, nc: int, *, missing_ok: bool = True) -> np.ndarray:
    """Return (N, 5) class/cx/cy/w/h labels; fail on segmentation or malformed labels."""
    path = Path(path)
    if not path.exists():
        if missing_ok:
            return np.empty((0, 5), dtype=np.float64)
        raise FileNotFoundError(f"Missing detection label: {path}")
    labels: list[list[float]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            fields = [float(value) for value in line.split()]
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: non-numeric label") from error
        if len(fields) != 5:
            raise ValueError(f"{path}:{line_number}: expected 5 detection fields, got {len(fields)}")
        category, cx, cy, width, height = fields
        if not all(math.isfinite(value) for value in fields):
            raise ValueError(f"{path}:{line_number}: non-finite label")
        if category != int(category) or not 0 <= category < nc:
            raise ValueError(f"{path}:{line_number}: class {category} outside [0, {nc - 1}]")
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"{path}:{line_number}: normalized box outside valid range")
        labels.append(fields)
    return np.asarray(labels, dtype=np.float64).reshape(-1, 5)


def xywhn_to_xyxy(labels: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert normalized centers to clipped, original-image pixel xyxy boxes."""
    coordinates = np.asarray(labels, dtype=np.float64).reshape(-1, 5)[:, 1:]
    result = np.empty((len(coordinates), 4), dtype=np.float64)
    result[:, 0] = (coordinates[:, 0] - coordinates[:, 2] / 2) * width
    result[:, 1] = (coordinates[:, 1] - coordinates[:, 3] / 2) * height
    result[:, 2] = (coordinates[:, 0] + coordinates[:, 2] / 2) * width
    result[:, 3] = (coordinates[:, 1] + coordinates[:, 3] / 2) * height
    result[:, [0, 2]] = np.clip(result[:, [0, 2]], 0, width)
    result[:, [1, 3]] = np.clip(result[:, [1, 3]], 0, height)
    return result


def clipped_xyxy_to_yolo(
    box: Iterable[float], width: int, height: int, *, min_size: float = 1.0
) -> tuple[float, float, float, float] | None:
    """Clip a half-open xyxy box and return normalized cx, cy, w, h."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    coords = [float(value) for value in box]
    if len(coords) != 4 or not all(math.isfinite(value) for value in coords):
        raise ValueError(f"Invalid xyxy box: {coords}")
    x1, y1, x2, y2 = coords
    x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
    y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
    if x2 - x1 < min_size or y2 - y1 < min_size:
        return None
    return ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height)


def audit_dataset(path: str | Path, *, check_images: bool = False) -> dict[str, Any]:
    """Read labels without changing the dataset; report negative/missing labels separately."""
    spec = load_data_yaml(path)
    report: dict[str, Any] = {"yaml": str(spec.yaml_path), "path": str(spec.root), "names": list(spec.names), "splits": {}}
    split_paths: dict[str, set[Path]] = {}
    for split in spec.splits:
        images = resolve_images(spec, split)
        split_paths[split] = set(images)
        counts: Counter[int] = Counter()
        missing: list[str] = []
        errors: list[str] = []
        negative = 0
        duplicate_rows = 0
        for image in images:
            try:
                label = image_to_label_path(image)
                if not label.exists():
                    missing.append(str(label))
                labels = read_yolo_labels(label, spec.nc)
                if len(labels) == 0 and label.exists():
                    negative += 1
                counts.update(int(value) for value in labels[:, 0])
                duplicate_rows += len(labels) - len(np.unique(labels, axis=0))
                if check_images:
                    from PIL import Image

                    with Image.open(image) as opened:
                        opened.verify()
            except (ValueError, OSError) as error:
                errors.append(str(error))
        report["splits"][split] = {
            "images": len(images), "instances": {name: counts[index] for index, name in enumerate(spec.names)},
            "empty_negative_labels": negative, "missing_labels": len(missing),
            "missing_label_examples": missing[:10], "invalid_files": len(errors), "error_examples": errors[:20],
            "duplicate_label_rows": duplicate_rows,
        }
    overlaps: dict[str, int] = {}
    split_names = list(split_paths)
    for index, first in enumerate(split_names):
        for second in split_names[index + 1:]:
            overlaps[f"{first}/{second}"] = len(split_paths[first] & split_paths[second])
    report["same_path_split_overlap"] = overlaps
    report["leakage_note"] = "Path overlap is checked; temporal/content leakage requires sequence manifests or hashes."
    return report


def save_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
````

## utils/evaluation.py

````python
"""Original-pixel COCO evaluation, operating-point errors, and measured runtime.

Area AP uses COCO's native 32²/96² pixel ranges, not normalized box areas or
letterboxed training dimensions. Counts never invent a true-negative box set.
"""
from __future__ import annotations

import copy
import csv
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from utils.data import image_to_label_path, read_yolo_labels, xywhn_to_xyxy

LOGGER = logging.getLogger(__name__)


def build_coco_ground_truth(
    images: Sequence[Path], names: Sequence[str]
) -> tuple[dict[str, Any], dict[Path, int]]:
    """Assign deterministic image/category IDs and convert YOLO GT to COCO boxes."""
    dataset: dict[str, Any] = {
        "info": {"description": "YOLO detection validation in original image coordinates"}, "licenses": [],
        "images": [], "annotations": [], "categories": [{"id": index + 1, "name": name} for index, name in enumerate(names)],
    }
    image_ids: dict[Path, int] = {}
    for image_id, path in enumerate(images, start=1):
        path = path.resolve()
        image_ids[path] = image_id
        with Image.open(path) as image:
            width, height = image.size
            if image.getexif().get(274, 1) != 1:
                raise ValueError(f"EXIF-rotated image {path}: bake orientation into pixels and labels before evaluation.")
        dataset["images"].append({"id": image_id, "file_name": str(path), "width": width, "height": height})
        labels = read_yolo_labels(image_to_label_path(path), len(names), missing_ok=False)
        boxes = xywhn_to_xyxy(labels, width, height)
        for label, (x1, y1, x2, y2) in zip(labels, boxes):
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Degenerate GT after clipping: {path}")
            dataset["annotations"].append({
                "id": len(dataset["annotations"]) + 1, "image_id": image_id, "category_id": int(label[0]) + 1,
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "area": float((x2 - x1) * (y2 - y1)), "iscrowd": 0,
            })
    return dataset, image_ids


def nullable_average(values: Any) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    valid = values[np.isfinite(values) & (values >= 0)]
    return float(valid.mean()) if valid.size else None


def evaluate_coco(ground_truth: dict[str, Any], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute standard COCO bbox AP. Missing GT in a class/area is JSON null."""
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as error:
        raise RuntimeError("AP_small/medium/large requires pycocotools; install project requirements in the existing conda env.") from error
    coco_gt = COCO()
    coco_gt.dataset = copy.deepcopy(ground_truth)
    coco_gt.createIndex()
    if predictions:
        coco_dt = coco_gt.loadRes(copy.deepcopy(predictions))
    else:
        # COCO.loadRes([]) indexes anns[0]; construct a genuinely empty result API instead.
        coco_dt = COCO()
        coco_dt.dataset = {
            "info": copy.deepcopy(ground_truth.get("info", {})),
            "images": copy.deepcopy(ground_truth["images"]),
            "categories": copy.deepcopy(ground_truth["categories"]), "annotations": [],
        }
        coco_dt.createIndex()
    evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
    evaluator.params.imgIds = [image["id"] for image in ground_truth["images"]]
    evaluator.params.catIds = [category["id"] for category in ground_truth["categories"]]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    precision = evaluator.eval["precision"]  # T x R x K x A x M
    recall = evaluator.eval["recall"]  # T x K x A x M
    stats = evaluator.stats
    metric_names = ("mAP50_95", "mAP50", "mAP75", "AP_small", "AP_medium", "AP_large", "AR_1", "AR_10", "AR_100", "AR_small", "AR_medium", "AR_large")
    result: dict[str, Any] = {name: (float(value) if value >= 0 else None) for name, value in zip(metric_names, stats)}
    result["per_class"] = {}
    for index, category in enumerate(ground_truth["categories"]):
        result["per_class"][category["name"]] = {
            "AP50_95": nullable_average(precision[:, :, index, 0, -1]),
            "AP50": nullable_average(precision[0, :, index, 0, -1]),
            "AP_small": nullable_average(precision[:, :, index, 1, -1]),
            "AP_medium": nullable_average(precision[:, :, index, 2, -1]),
            "AP_large": nullable_average(precision[:, :, index, 3, -1]),
            "AR_100": nullable_average(recall[:, index, 0, -1]),
        }
    result["definition"] = {
        "coordinates": "original image pixels", "iou": "0.50:0.05:0.95", "max_detections": [1, 10, 100],
        "small_pixels_squared": [0, 32 ** 2], "medium_pixels_squared": [32 ** 2, 96 ** 2],
        "large_pixels_squared": [96 ** 2, 1e10], "undefined": "null when no eligible GT",
        "crowd_note": "YOLO txt has no crowd/ignore information; all supplied boxes are iscrowd=0.",
    }
    return result


def pairwise_iou(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    boxes1, boxes2 = np.asarray(boxes1).reshape(-1, 4), np.asarray(boxes2).reshape(-1, 4)
    intersection = np.maximum(
        np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:]) - np.maximum(boxes1[:, None, :2], boxes2[None, :, :2]), 0
    ).prod(axis=-1)
    area1 = np.maximum(boxes1[:, 2:] - boxes1[:, :2], 0).prod(axis=-1)
    area2 = np.maximum(boxes2[:, 2:] - boxes2[:, :2], 0).prod(axis=-1)
    return intersection / np.maximum(area1[:, None] + area2[None, :] - intersection, 1e-12)


def xywh_to_xyxy(box: Sequence[float]) -> list[float]:
    x, y, width, height = box
    return [x, y, x + width, y + height]


def fixed_threshold_metrics(
    ground_truth: dict[str, Any], predictions: list[dict[str, Any]], *, conf: float = 0.25, iou: float = 0.5,
    focus_names: Sequence[str] = ("person", "box", "laptop", "chair"),
) -> dict[str, Any]:
    """Score-sorted one-to-one, same-class IoU matching at an explicit operating point."""
    if not (0 <= conf <= 1 and 0 < iou <= 1):
        raise ValueError("Invalid confidence or matching IoU threshold.")
    gt_groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    pred_groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for item in ground_truth["annotations"]:
        gt_groups[(item["image_id"], item["category_id"])].append(item)
    for item in predictions:
        if item["score"] >= conf:
            pred_groups[(item["image_id"], item["category_id"])].append(item)
    counts: dict[int, dict[str, int]] = {category["id"]: {"TP": 0, "FP": 0, "FN": 0, "GT": 0} for category in ground_truth["categories"]}
    for key in gt_groups.keys() | pred_groups.keys():
        gt = gt_groups[key]
        pred = sorted(pred_groups[key], key=lambda value: value["score"], reverse=True)
        gt_boxes = np.asarray([xywh_to_xyxy(item["bbox"]) for item in gt], dtype=np.float64).reshape(-1, 4)
        pred_boxes = np.asarray([xywh_to_xyxy(item["bbox"]) for item in pred], dtype=np.float64).reshape(-1, 4)
        overlaps = pairwise_iou(pred_boxes, gt_boxes)
        matched = np.zeros(len(gt), dtype=bool)
        true_positive = 0
        for row in overlaps:
            candidates = np.where((row >= iou) & ~matched)[0]
            if len(candidates):
                best = candidates[np.argmax(row[candidates])]
                matched[best] = True
                true_positive += 1
        class_counts = counts[key[1]]
        class_counts["TP"] += true_positive
        class_counts["FP"] += len(pred) - true_positive
        class_counts["FN"] += len(gt) - true_positive
        class_counts["GT"] += len(gt)

    def summarize(count: Mapping[str, int]) -> dict[str, Any]:
        tp, fp, fn = count["TP"], count["FP"], count["FN"]
        return {
            **count, "Precision": tp / (tp + fp) if tp + fp else None,
            "Recall": tp / (tp + fn) if tp + fn else None,
            "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "false_discovery_rate": fp / (tp + fp) if tp + fp else None,
            "FP_per_image": fp / len(ground_truth["images"]) if ground_truth["images"] else None,
        }

    per_class = {category["name"]: summarize(counts[category["id"]]) for category in ground_truth["categories"]}
    totals = {key: sum(value[key] for value in counts.values()) for key in ("TP", "FP", "FN", "GT")}
    return {
        "confidence": conf, "matching_iou": iou, "micro": summarize(totals), "per_class": per_class,
        "focus": {name: per_class.get(name, {"status": "not_in_dataset"}) for name in focus_names},
        "definition": "FP/(TP+FP) is false discovery rate; true-negative FPR is undefined for open-set box detection.",
    }


def profile_model(model: Any, imgsz: int = 640) -> dict[str, Any]:
    """Count parameters and approximate FLOPs at actual input size, with custom sampling costs.

    THOP counts standard module MACs. Add sampling/mixing FLOPs for deformable
    aggregation and matrix multiplication in YOLO Attention; the remaining
    activations/softmax/coordinate arithmetic are explicitly omitted.
    """
    import torch

    # Ultralytics YOLO itself is an nn.Module; DetectionModel.model is a graph
    # container that cannot execute skip/concat routing on its own.
    core = model.model if hasattr(model, "predictor") and hasattr(model, "task") else model
    result: dict[str, Any] = {
        "parameters": sum(parameter.numel() for parameter in core.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in core.parameters() if parameter.requires_grad),
        "imgsz": [imgsz, imgsz], "batch": 1,
    }
    hooks: list[Any] = []
    try:
        import thop

        network = copy.deepcopy(core).eval()
        parameter = next(network.parameters())
        sample = torch.zeros(1, 3, imgsz, imgsz, device=parameter.device, dtype=parameter.dtype)
        extra: dict[str, float] = {"deformable_sampling_flops": 0.0, "attention_matmul_flops": 0.0}
        unknown_dcn: list[str] = []

        def sampling_hook(module: Any, inputs: Any, output: Any) -> None:
            effective_backend = getattr(module, "export_mode", None) or getattr(module, "backend", "")
            if str(effective_backend) in {"conv", "static"}:
                return
            if not isinstance(output, torch.Tensor):
                unknown_dcn.append(type(module).__name__)
                return
            kernel = getattr(module, "kernel_size", getattr(module, "k", None))
            if kernel is None:
                unknown_dcn.append(type(module).__name__)
                return
            points = int(kernel) ** 2 if isinstance(kernel, int) else int(kernel[0]) * int(kernel[1])
            # Bilinear interpolation: 4 multiplies + 3 adds; modulation + sum: 2.
            extra["deformable_sampling_flops"] += float(output.numel() * points * 9)

        def attention_hook(module: Any, inputs: Any, output: Any) -> None:
            feature = inputs[0]
            if feature.ndim == 4 and all(hasattr(module, name) for name in ("num_heads", "key_dim", "head_dim")):
                batch, _, height, width = feature.shape
                tokens = height * width
                extra["attention_matmul_flops"] += float(2 * batch * module.num_heads * tokens ** 2 * (module.key_dim + module.head_dim))

        for module in network.modules():
            if type(module).__name__ == "DCNv3":
                hooks.append(module.register_forward_hook(sampling_hook))
            if type(module).__name__ == "Attention":
                hooks.append(module.register_forward_hook(attention_hook))
        with torch.inference_mode():
            macs, _ = thop.profile(network, inputs=(sample,), verbose=False)
        result.update({
            "standard_thop_gmacs": float(macs / 1e9), "standard_thop_gflops": float(2 * macs / 1e9),
            "estimated_gflops": float((2 * macs + sum(extra.values())) / 1e9),
            "custom_gflops": {key: value / 1e9 for key, value in extra.items()},
            "unsupported_sampling_modules": unknown_dcn,
            "flops_note": "Estimate: standard THOP MACs x2 + analytic bilinear/modulation/mixing + Attention matmuls. "
                          "Excludes softmax, activations, DyHead resize/mixing, coordinate arithmetic, memory traffic and framework overhead. "
                          "Use measured latency/FPS for deployment comparisons.",
        })
        if extra["deformable_sampling_flops"] or unknown_dcn:
            LOGGER.warning("Custom DCN FLOPs are an analytic estimate; standard THOP alone undercounts sampling.")
    except (ImportError, RuntimeError, ValueError, AttributeError, TypeError) as error:
        LOGGER.warning("FLOPs could not be counted: %s", error)
        result.update({"estimated_gflops": None, "flops_error": str(error)})
    finally:
        for hook in hooks:
            hook.remove()
    return result


def benchmark_model(
    model: Any, images: Sequence[Path], *, imgsz: int = 640, device: str = "0", half: bool = False,
    warmup: int = 10, runs: int = 50, conf: float = 0.25, iou: float = 0.7, max_det: int = 300,
) -> dict[str, Any]:
    """Measure synchronized batch=1 raw forward and complete in-memory prediction."""
    import cv2
    import torch
    from ultralytics.utils.torch_utils import select_device

    if runs < 1 or warmup < 0:
        raise ValueError("Benchmark runs must be >=1 and warmup >=0.")
    selected = select_device(device)
    if half and selected.type != "cuda":
        raise ValueError("FP16 benchmarking requires CUDA; use FP32 on CPU.")
    network = model.model.to(selected).eval()
    network.half() if half else network.float()
    sample = torch.zeros(1, 3, imgsz, imgsz, device=selected, dtype=torch.float16 if half else torch.float32)

    def synchronize() -> None:
        if selected.type == "cuda":
            torch.cuda.synchronize(selected)

    def summarize(milliseconds: list[float]) -> dict[str, float]:
        values = np.asarray(milliseconds, dtype=np.float64)
        mean = float(values.mean())
        return {"latency_ms_mean": mean, "latency_ms_median": float(np.median(values)), "latency_ms_p95": float(np.percentile(values, 95)), "FPS": 1000.0 / mean}

    forward_times: list[float] = []
    with torch.inference_mode():
        for _ in range(warmup):
            network(sample)
        synchronize()
        for _ in range(runs):
            synchronize()
            start = time.perf_counter()
            network(sample)
            synchronize()
            forward_times.append((time.perf_counter() - start) * 1000)
    cached_images = []
    for path in images[:min(16, len(images))]:
        loaded = cv2.imread(str(path))
        if loaded is None:
            raise OSError(f"OpenCV failed to decode benchmark image: {path}")
        cached_images.append(loaded)
    if not cached_images:
        raise ValueError("No images for pipeline benchmark.")
    options = dict(imgsz=imgsz, device=device, half=half, conf=conf, iou=iou, max_det=max_det, verbose=False, save=False, rect=False)
    # Predictor creation and AutoBackend initialization must not enter the timed region.
    model.predict(source=cached_images[0], **options)
    for index in range(warmup):
        model.predict(source=cached_images[index % len(cached_images)], **options)
    synchronize()
    pipeline_times: list[float] = []
    for index in range(runs):
        synchronize()
        start = time.perf_counter()
        model.predict(source=cached_images[index % len(cached_images)], **options)
        synchronize()
        pipeline_times.append((time.perf_counter() - start) * 1000)
    return {
        "device": str(selected), "gpu_name": torch.cuda.get_device_name(selected) if selected.type == "cuda" else None,
        "precision": "FP16" if half else "FP32", "imgsz": [imgsz, imgsz], "batch": 1,
        "warmup": warmup, "iterations": runs, "cuda_synchronized": selected.type == "cuda",
        "raw_forward": summarize(forward_times), "prediction_pipeline": summarize(pipeline_times),
        "definition": "Raw forward uses an allocated square tensor and excludes preprocessing/NMS. "
                      "Pipeline uses cached original images and includes preprocess, transfer, inference, NMS and Results construction. "
                      "Both exclude file decoding, SAM2, SLAM and rendering; output transfer to CPU is not timed.",
        "confidence": conf, "nms_iou": iou, "max_det": max_det,
    }


def write_comparison_csv(path: str | Path, reports: Mapping[str, dict[str, Any]]) -> None:
    """Write one comparable model per row, preserving missing measurements as blanks."""
    rows = []
    for label, report in reports.items():
        metrics, coco = report["ultralytics"], report.get("coco", {})
        complexity, speed = report.get("complexity", {}), report.get("benchmark", {})
        rows.append({
            "model": label, "weights": report["weights"], "images": report["images"],
            "mAP50": metrics.get("mAP50"), "mAP50_95": metrics.get("mAP50_95"),
            "Precision": metrics.get("Precision"), "Recall": metrics.get("Recall"), "F1": metrics.get("F1"),
            "AP_small": coco.get("AP_small"), "AP_medium": coco.get("AP_medium"), "AP_large": coco.get("AP_large"),
            "parameters": complexity.get("parameters"), "estimated_GFLOPs": complexity.get("estimated_gflops"),
            "raw_forward_latency_ms": speed.get("raw_forward", {}).get("latency_ms_mean"),
            "raw_forward_FPS": speed.get("raw_forward", {}).get("FPS"),
            "pipeline_latency_ms": speed.get("prediction_pipeline", {}).get("latency_ms_mean"),
            "pipeline_FPS": speed.get("prediction_pipeline", {}).get("FPS"),
        })
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
````

## val.py

````python
"""Validate DG-YOLO or the YOLO11n baseline with original-pixel area AP."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np

from scripts.auto_label import build_class_map
from utils.data import load_data_yaml, normalize_names, resolve_images, save_json
from utils.evaluation import (
    benchmark_model, build_coco_ground_truth, evaluate_coco, fixed_threshold_metrics,
    profile_model, write_comparison_csv,
)

LOGGER = logging.getLogger("dg_yolo.val")


def collecting_validator(
    names: list[str], image_ids: dict[Path, int], predictions: list[dict[str, Any]], seen: set[Path]
) -> type:
    """Extend pinned Ultralytics validation, remapping teacher IDs by exact names.

    A COCO model uses cat=15/dog=16; Dynamic-SLAM-YOLO uses cat=1/dog=2.
    Matching these raw IDs would silently report incorrect baseline metrics.
    """
    import torch
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.utils.metrics import ConfusionMatrix

    class ClassMappedDetectionValidator(DetectionValidator):
        def init_metrics(self, model: Any) -> None:
            self.source_names = normalize_names(model.names)
            self.source_to_target, missing = build_class_map(model.names, names)
            if not self.source_to_target:
                raise ValueError("Model and dataset have no matching class names; use a trained checkpoint with explicit names.")
            if missing:
                LOGGER.warning("Model has no predictor for dataset classes: %s; those GT boxes become false negatives.", missing)
            super().init_metrics(model)
            # The native NMS infers nc from the raw detection tensor for task=detect;
            # only evaluated class IDs and metric/plot names change here.
            self.names = dict(enumerate(names))
            self.nc = len(names)
            self.metrics.names = self.names
            self.class_map = list(range(1, len(names) + 1))
            self.is_coco = self.is_lvis = False
            self.confusion_matrix = ConfusionMatrix(names=self.names, save_matches=self.args.plots and self.args.visualize)

        def postprocess(self, preds: Any) -> list[dict[str, Any]]:
            processed = super().postprocess(preds)
            remapped: list[dict[str, Any]] = []
            for item in processed:
                if not isinstance(item, dict) or "cls" not in item:
                    raise RuntimeError("Validator postprocess API changed. Use the pinned Ultralytics 8.3.231 version.")
                target_ids = torch.full_like(item["cls"], -1)
                for source, target in self.source_to_target.items():
                    target_ids[item["cls"] == source] = target
                keep = target_ids >= 0
                filtered = {key: value[keep] for key, value in item.items()}
                filtered["cls"] = target_ids[keep]
                remapped.append(filtered)
            return remapped

        def update_metrics(self, preds: list[dict[str, Any]], batch: dict[str, Any]) -> None:
            for index, pred in enumerate(preds):
                prepared = self._prepare_batch(index, batch)
                path = Path(prepared["im_file"]).resolve()
                if path not in image_ids:
                    raise ValueError(f"Validator image not in evaluation GT: {path}")
                seen.add(path)
                scaled = self.scale_preds(pred, prepared)
                boxes = scaled["bboxes"].detach().cpu().numpy()
                classes = scaled["cls"].detach().cpu().numpy().astype(int)
                confidence = scaled["conf"].detach().cpu().numpy()
                for box, category, score in zip(boxes, classes, confidence):
                    x1, y1, x2, y2 = [float(value) for value in box]
                    if x2 <= x1 or y2 <= y1:
                        continue
                    predictions.append({
                        "image_id": image_ids[path], "category_id": int(category) + 1,
                        "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score),
                    })
            super().update_metrics(preds, batch)

    return ClassMappedDetectionValidator


def evaluate_one(
    weights: str, label: str, args: argparse.Namespace, output: Path,
    dataset_yaml: Path, ground_truth: dict[str, Any], image_ids: dict[Path, int], images: list[Path], names: list[str],
) -> dict[str, Any]:
    from models.yolo11n_dg import load_model

    model = load_model(weights)
    checkpoint_parameters = sum(parameter.numel() for parameter in model.model.parameters())
    predictions: list[dict[str, Any]] = []
    seen: set[Path] = set()
    validator = collecting_validator(names, image_ids, predictions, seen)
    LOGGER.info("Validating %s: %s", label, weights)
    metrics = model.val(
        validator=validator, data=str(dataset_yaml), split=args.split, imgsz=args.imgsz,
        batch=args.batch, device=args.device, workers=args.workers, half=args.half,
        conf=args.conf, iou=args.iou, max_det=args.max_det, plots=not args.no_plots,
        project=str(output), name=label, exist_ok=True, verbose=True, save_json=False,
    )
    if seen != set(image_ids):
        raise RuntimeError(f"Validation coverage mismatch: expected {len(image_ids)}, saw {len(seen)}. No partial AP is reported.")
    directory = output / label
    save_json(directory / "coco_predictions.json", predictions)
    standard = {
        "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
        "Precision": float(metrics.box.mp), "Recall": float(metrics.box.mr),
        "F1": float(np.asarray(metrics.box.f1).mean()) if len(metrics.box.f1) else 0.0,
        "definition": "Ultralytics AP and macro P/R/F1 at its best mean-F1 confidence operating point, IoU=0.5. "
                      "The explicit fixed confidence counts are reported separately.",
        "per_class": {},
    }
    for index, category in enumerate(metrics.box.ap_class_index):
        standard["per_class"][names[int(category)]] = {
            "Precision": float(metrics.box.p[index]), "Recall": float(metrics.box.r[index]),
            "F1": float(metrics.box.f1[index]), "mAP50": float(metrics.box.ap50[index]),
            "mAP50_95": float(metrics.box.ap[index]),
        }
    report: dict[str, Any] = {
        "weights": weights, "data": str(dataset_yaml), "split": args.split, "images": len(images),
        "target_names": names, "model_names": normalize_names(model.names),
        "class_mapping": "source names -> target IDs (table aliases dining table)",
        "validation_confidence_floor": args.conf, "nms_iou": args.iou, "max_det": args.max_det,
        "ultralytics": standard,
        "fixed_threshold": fixed_threshold_metrics(ground_truth, predictions, conf=args.fixed_conf, iou=args.match_iou, focus_names=args.focus_classes),
    }
    if args.skip_coco:
        report["coco"] = {"status": "explicitly_skipped", "AP_small": None, "AP_medium": None, "AP_large": None}
    else:
        report["coco"] = evaluate_coco(ground_truth, predictions)
    if args.skip_profile:
        report["complexity"] = {"status": "explicitly_skipped"}
    else:
        report["complexity"] = profile_model(model, args.imgsz)
        report["complexity"]["deployed_parameters"] = report["complexity"]["parameters"]
        report["complexity"]["parameters"] = checkpoint_parameters
        report["complexity"]["parameter_note"] = "parameters is the checkpoint count; deployed_parameters is measured after validation fusion."
    if not args.skip_benchmark:
        report["benchmark"] = benchmark_model(
            model, images, imgsz=args.imgsz, device=args.device, half=args.half,
            warmup=args.warmup, runs=args.benchmark_runs, conf=args.fixed_conf, iou=args.iou, max_det=args.max_det,
        )
    save_json(directory / "metrics.json", report)
    write_comparison_csv(directory / "metrics.csv", {label: report})
    LOGGER.info("%s results: %s", label, directory / "metrics.json")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="Trained best.pt/last.pt; model YAML evaluates random weights")
    parser.add_argument("--baseline-weights", help="Optional separately fine-tuned YOLO11n baseline checkpoint")
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--conf", type=float, default=0.001, help="AP confidence floor; use a low floor for PR/AP")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    parser.add_argument("--fixed-conf", type=float, default=0.25, help="Confidence for operational TP/FP/FN")
    parser.add_argument("--match-iou", type=float, default=0.5, help="IoU for operational one-to-one matching")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--focus-classes", nargs="+", default=["person", "box", "laptop", "chair"])
    parser.add_argument("--project", default="runs/dynamic_yolo/eval")
    parser.add_argument("--name", default="comparison")
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--skip-coco", action="store_true", help="Explicitly skip area AP if pycocotools is unavailable")
    parser.add_argument("--skip-profile", action="store_true", help="Skip FLOP profiling to save memory")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--benchmark-runs", type=int, default=50)
    return parser


def main() -> None:
    from utils.common import ensure_conda, resolve_data_config, resolve_path, setup_logging

    ensure_conda()
    from ultralytics.utils.files import increment_path
    args = build_parser().parse_args()
    if not (0 <= args.conf <= args.fixed_conf <= 1 and 0 < args.iou <= 1 and 0 < args.match_iou <= 1):
        raise ValueError("Thresholds must be valid and --conf must not exceed --fixed-conf.")
    if args.imgsz < 32 or args.imgsz % 32 or args.batch < 1 or args.max_det < 1:
        raise ValueError("imgsz must be a positive multiple of 32, batch/max-det must be positive.")
    output = increment_path(resolve_path(args.project) / args.name, exist_ok=args.exist_ok, mkdir=True)
    setup_logging(output / "evaluation.log")
    data = resolve_data_config(args.data)
    spec = load_data_yaml(data)
    images = resolve_images(spec, args.split)
    ground_truth, image_ids = build_coco_ground_truth(images, spec.names)
    save_json(output / "coco_ground_truth.json", ground_truth)
    reports = {"dg": evaluate_one(args.weights, "dg", args, output, data, ground_truth, image_ids, images, list(spec.names))}
    if args.baseline_weights:
        reports["baseline"] = evaluate_one(args.baseline_weights, "baseline", args, output, data, ground_truth, image_ids, images, list(spec.names))
        reports["dg"]["comparison_note"] = "Use the same data splits, fine-tuning schedule, seed and evaluation thresholds for architecture ablations."
    save_json(output / "comparison.json", reports)
    write_comparison_csv(output / "comparison.csv", reports)
    LOGGER.info("Evaluation and comparisons saved to %s", output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as error:
        LOGGER.error("Evaluation failed: %s", error)
        raise SystemExit(1) from error
````

## 训练与评估命令

```powershell
Set-Location E:\VSLAM_ZHL\dg_yolo
conda activate yolov11
python -m pytest tests -q
python train.py --config configs/train-rtx3080ti.yaml --name yolo11n_dg_b4
# 当前中断任务：从已审计的 epoch20.pt 恢复到新的输出目录。
python train.py --config configs/train-stable-fp32.yaml --resume runs/dynamic_yolo/yolo11n_dg_b4/weights/epoch20.pt --resume-name yolo11n_dg_b4_recovered_fp32
# 新任务生成 best.pt 后再评估和导出。
python val.py --weights runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt --device 0 --batch 4
python export.py --model runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt --format onnx --dcn-export pytorch --opset 17
```
