# 评估工具

本目录包含 MSF-SLAM 的轨迹评估工具，用于计算估计轨迹与真值轨迹之间的误差指标。

---

## 评估指标

| 指标 | 说明 | 适用场景 |
|------|------|----------|
| **ATE** (Absolute Trajectory Error) | 绝对轨迹误差，对齐后逐点计算平移误差 | 轨迹整体精度评估 |
| **RPE** (Relative Pose Error) | 相对位姿误差，测量相邻帧间的运动误差 | 漂移率分析 |

---

## 工具说明

### 1. associate.py — 时间戳关联

将 RGB 图像和 Depth 图像按时间戳匹配，生成 `associations.txt`。

```bash
python3 evaluation/associate.py \
    dataset/rgbd_dataset_freiburg3_walking_xyz/rgb.txt \
    dataset/rgbd_dataset_freiburg3_walking_xyz/depth.txt \
    -o dataset/rgbd_dataset_freiburg3_walking_xyz/associations.txt
```

| 参数 | 说明 |
|------|------|
| `--offset` | 时间偏移（秒，默认 0.0） |
| `--max_difference` | 最大时间差（秒，默认 0.02） |

---

### 2. evaluate_ate.py — ATE 评估（RGB-D）

使用刚体变换（旋转 + 平移）对齐轨迹，**不估计尺度**。适用于 RGB-D SLAM。

```bash
python3 evaluation/evaluate_ate.py \
    dataset/rgbd_dataset_freiburg3_walking_xyz/groundtruth.txt \
    output/YYYYMMDD_HHMMSS/CameraTrajectory.txt \
    --plot ate_result --verbose
```

| 参数 | 说明 |
|------|------|
| `--offset` | 时间偏移（秒） |
| `--scale` | 轨迹缩放因子（默认 1.0） |
| `--max_difference` | 时间匹配最大差值（秒，默认 0.02） |
| `--plot FILE` | 保存 2D/3D 轨迹对比图 |
| `--save FILE` | 保存对齐后的轨迹 |
| `--save_associations FILE` | 保存匹配的位姿对 |
| `--verbose` | 输出完整统计信息 |

**输出统计指标：**
- RMSE、Mean、Median、Std、Min、Max（单位：米）

---

### 3. evaluate_ate_scale.py — ATE 评估（单目）

使用相似变换（旋转 + 平移 + 尺度）对齐轨迹，**自动估计最优尺度**。适用于单目 SLAM。

```bash
python3 evaluation/evaluate_ate_scale.py \
    dataset/rgbd_dataset_freiburg3_walking_xyz/groundtruth.txt \
    output/YYYYMMDD_HHMMSS/CameraTrajectory.txt \
    --plot ate_result --verbose
```

| 参数 | 说明 |
|------|------|
| `--save_scale FILE` | 保存计算得到的最优尺度因子 |

**输出统计指标：**
- RMSE、Mean、Median、Std、Min、Max（单位：米）
- 估计的尺度因子

---

### 4. evaluate_rpe.py — RPE 评估

计算相邻帧间的相对运动误差，用于分析漂移率。

```bash
python3 evaluation/evaluate_rpe.py \
    dataset/rgbd_dataset_freiburg3_walking_xyz/groundtruth.txt \
    output/YYYYMMDD_HHMMSS/CameraTrajectory.txt \
    --fixed_delta --delta 1.0 --delta_unit m \
    --plot rpe_result --verbose
```

| 参数 | 说明 |
|------|------|
| `--fixed_delta` | 固定间隔模式（比较固定间隔后的帧） |
| `--delta` | 间隔大小（默认 1.0） |
| `--delta_unit` | 间隔单位：<br>`f`=帧, `s`=秒, `m`=米, `d`=角度, `r`=弧度 |
| `--max_pairs` | 最大比较对数（默认 10000，0=不限制） |
| `--plot FILE` | 保存 RPE 变化曲线图 |
| `--save FILE` | 保存详细结果 |

**输出统计指标：**
- 平移误差：RMSE、Mean、Median、Std、Min、Max（米）
- 旋转误差：RMSE、Mean、Median、Std、Min、Max（度）

---

### 5. batch_evaluate.py — 批量评估

自动识别数据集，批量计算 ATE 和 RPE，生成汇总报告。

```bash
python3 evaluation/batch_evaluate.py \
    --runs output/ \
    --output-dir evaluation_results \
    --plot
```

| 参数 | 说明 |
|------|------|
| `--runs DIR` | 运行结果目录（默认 `output/`） |
| `--output-dir DIR` | 评估结果输出目录（默认 `evaluation_results`） |
| `--plot` | 生成轨迹图和 RPE 图 |
| `--ate-only` | 仅计算 ATE，跳过 RPE |

**输出文件：**
- `summary.txt` — 文本格式汇总
- `results.csv` — CSV 格式详细结果

**支持的自动识别数据集：**
- TUM RGB-D：`rgbd_dataset_freiburg*`
- Bonn RGB-D：`rgbd_bonn*`

---

## 使用流程

### 单次评估

```bash
# 1. 运行 SLAM 获取轨迹
./Examples/RGB-D/rgbd_tum Vocabulary/ORBvoc.txt Examples/RGB-D/TUM3.yaml \
    dataset/rgbd_dataset_freiburg3_walking_xyz \
    dataset/rgbd_dataset_freiburg3_walking_xyz/associations.txt

# 2. 评估 ATE
python3 evaluation/evaluate_ate.py \
    dataset/rgbd_dataset_freiburg3_walking_xyz/groundtruth.txt \
    CameraTrajectory.txt --plot ate_result --verbose

# 3. 评估 RPE（每米漂移）
python3 evaluation/evaluate_rpe.py \
    dataset/rgbd_dataset_freiburg3_walking_xyz/groundtruth.txt \
    CameraTrajectory.txt --fixed_delta --delta 1.0 --delta_unit m --verbose
```

### 批量评估

```bash
# 评估 output/ 下所有运行结果
python3 evaluation/batch_evaluate.py --plot
```

---

## 轨迹文件格式

输入/输出的轨迹文件采用 TUM RGB-D 格式：

```
timestamp tx ty tz qx qy qz qw
```

| 字段 | 说明 |
|------|------|
| `timestamp` | 时间戳（秒） |
| `tx ty tz` | 平移向量（米） |
| `qx qy qz qw` | 四元数旋转 |

---

## 评估结果解读

### ATE RMSE
- **< 0.02 m**：优秀，适合精确定位应用
- **0.02 ~ 0.05 m**：良好，适用于大多数 SLAM 场景
- **0.05 ~ 0.10 m**：一般，可能存在较大漂移
- **> 0.10 m**：较差，需检查系统配置或数据集

### RPE (per meter)
- **< 1%**：优秀，低漂移率
- **1% ~ 3%**：良好，日常使用可接受
- **3% ~ 5%**：一般，高速运动时可能漂移
- **> 5%**：较差，需优化系统
