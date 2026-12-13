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
