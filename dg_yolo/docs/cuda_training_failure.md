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
