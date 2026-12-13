#!/usr/bin/env python3
"""
消融实验评估脚本 (Ablation Study Evaluator)

评估8组消融实验的ATE RMSE结果，生成汇总报告和CSV文件。

实验组合：
    Ablation_000: morphology=0, pyramid=0, fb_check=0 (all off)
    Ablation_001: morphology=1, pyramid=0, fb_check=0
    Ablation_010: morphology=0, pyramid=1, fb_check=0
    Ablation_011: morphology=1, pyramid=1, fb_check=0
    Ablation_100: morphology=0, pyramid=0, fb_check=1
    Ablation_101: morphology=1, pyramid=0, fb_check=1
    Ablation_110: morphology=0, pyramid=1, fb_check=1
    Ablation_111: morphology=1, pyramid=1, fb_check=1 (full)
"""

import os
import sys
import glob
import argparse
import subprocess
import json
import csv
from datetime import datetime

# 添加evaluation目录到路径，以便导入associate模块
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

try:
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')  # 无头模式，不显示图形
    import matplotlib.pyplot as plt
except ImportError:
    print("Warning: matplotlib not installed, will skip plotting")
    plt = None


def evaluate_ate(traj_file, gt_file, offset=0.0, max_diff=0.02):
    """
    使用ATE评估脚本计算RMSE
    """
    if not os.path.exists(traj_file):
        return None

    # 尝试调用evaluate_ate.py
    cmd = [
        sys.executable,
        os.path.join(SCRIPT_DIR, 'evaluate_ate.py'),
        gt_file,
        traj_file,
        '--offset', str(offset),
        '--max_difference', str(max_diff),
        '--verbose'
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        output = result.stdout + result.stderr

        # 解析RMSE
        for line in output.split('\n'):
            if 'RMSE' in line and 'm' in line:
                # 格式: "RMSE: 0.032417 m"
                parts = line.split()
                for i, p in enumerate(parts):
                    if 'RMSE:' in p or p == 'RMSE':
                        try:
                            rmse = float(parts[i + 1])
                            return rmse
                        except (IndexError, ValueError):
                            pass
        return None
    except Exception as e:
        print(f"Error evaluating {traj_file}: {e}")
        return None


def parse_trajectory_error_ate(gt_file, traj_file, offset=0.0, max_diff=0.02):
    """
    直接计算ATE RMSE，不调用子进程
    """
    if not os.path.exists(gt_file) or not os.path.exists(traj_file):
        return None

    try:
        # 导入associate模块
        sys.path.insert(0, SCRIPT_DIR)
        import importlib.util
        spec = importlib.util.spec_from_file_location("associate", os.path.join(SCRIPT_DIR, "associate.py"))
        associate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(associate)
    except Exception as e:
        print(f"Error loading associate.py: {e}")
        return None

    # 读取轨迹
    try:
        groundtruth = associate.read_file_list(gt_file)
        traj = associate.read_file_list(traj_file)
    except Exception as e:
        print(f"Error reading files: {e}")
        return None

    if not groundtruth or not traj:
        return None

    # 关联时间戳
    matches = associate.associate(groundtruth, traj, float(offset), float(max_diff))
    if len(matches) < 2:
        print(f"Warning: only {len(matches)} matches found")
        return None

    # 提取匹配的位姿
    gyro_scale = 1.0
    trans = []
    for a, b in matches:
        t = float(groundtruth[a][0])
        rx, ry, rz = float(groundtruth[a][1]), float(groundtruth[a][2]), float(groundtruth[a][3])
        tx, ty, tz = float(groundtruth[a][4]), float(groundtruth[a][5]), float(groundtruth[a][6])
        tx *= gyro_scale
        ty *= gyro_scale
        tz *= gyro_scale

        # 估计轨迹
        tx_e = float(traj[b][4]) * gyro_scale
        ty_e = float(traj[b][5]) * gyro_scale
        tz_e = float(traj[b][6]) * gyro_scale

        trans.append([tx, ty, tz, tx_e, ty_e, tz_e])

    trans = np.array(trans)

    # 计算ATE
    r, t, errors = align(trans[:, :3].T, trans[:, 3:].T)

    if errors is None or len(errors) == 0:
        return None

    rmse = np.sqrt(np.mean(errors ** 2))
    mean_error = np.mean(errors)
    median_error = np.median(errors)
    std_error = np.std(errors)
    min_error = np.min(errors)
    max_error = np.max(errors)

    return {
        'rmse': rmse,
        'mean': mean_error,
        'median': median_error,
        'std': std_error,
        'min': min_error,
        'max': max_error,
        'num_matches': len(matches)
    }


def align(model, data):
    """Align trajectories using Horn's method"""
    model_zerocentered = model - model.mean(axis=1, keepdims=True)
    data_zerocentered = data - data.mean(axis=1, keepdims=True)

    W = model_zerocentered @ data_zerocentered.T
    U, _, Vh = np.linalg.svd(W)

    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vh) < 0:
        S[2, 2] = -1

    rot = U @ S @ Vh
    trans = data.mean(axis=1, keepdims=True) - rot @ model.mean(axis=1, keepdims=True)
    model_aligned = rot @ model + trans
    alignment_error = model_aligned - data
    trans_error = np.sqrt(np.sum(alignment_error ** 2, axis=0))

    return rot, trans, trans_error


# 实验定义 (跳过 000 和 111)
EXPERIMENTS = [
    # {'name': 'Ablation_000', 'morphology': 0, 'pyramid': 0, 'fb_check': 0, 'desc': 'All off'},  # SKIPPED
    {'name': 'Ablation_001', 'morphology': 1, 'pyramid': 0, 'fb_check': 0, 'desc': 'Morph only'},
    {'name': 'Ablation_010', 'morphology': 0, 'pyramid': 1, 'fb_check': 0, 'desc': 'Pyramid only'},
    {'name': 'Ablation_011', 'morphology': 1, 'pyramid': 1, 'fb_check': 0, 'desc': 'Morph+Pyramid'},
    {'name': 'Ablation_100', 'morphology': 0, 'pyramid': 0, 'fb_check': 1, 'desc': 'FB only'},
    {'name': 'Ablation_101', 'morphology': 1, 'pyramid': 0, 'fb_check': 1, 'desc': 'Morph+FB'},
    {'name': 'Ablation_110', 'morphology': 0, 'pyramid': 1, 'fb_check': 1, 'desc': 'Pyramid+FB'},
    # {'name': 'Ablation_111', 'morphology': 1, 'pyramid': 1, 'fb_check': 1, 'desc': 'Full'},  # SKIPPED
]


def main():
    parser = argparse.ArgumentParser(description='Evaluate ablation experiments')
    parser.add_argument('--dataset', required=True,
                        help='Dataset name (e.g., rgbd_bonn_crowd2, rgbd_bonn_crowd3)')
    parser.add_argument('--gt-file', '-g', default='groundtruth.txt',
                        help='Ground truth file name')
    parser.add_argument('--output-dir', '-d', default='evaluation_results',
                        help='Output directory for results')
    parser.add_argument('--plot', action='store_true',
                        help='Generate plots')
    args = parser.parse_args()

    # 输出目录基于数据集名称
    output_base = f'output/ablation/{args.dataset}'
    dataset_dir = f'dataset/{args.dataset}'

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results = []

    print("=" * 70)
    print(f"Ablation Study Evaluation - {args.dataset}")
    print("=" * 70)
    print()

    # 评估每个实验
    for exp in EXPERIMENTS:
        exp_name = exp['name']
        exp_dir = os.path.join(output_base, exp_name)

        # 查找轨迹文件（可能在实验目录或子目录中）
        traj_file = os.path.join(exp_dir, 'CameraTrajectory.txt')
        if not os.path.exists(traj_file):
            # 查找最近的时间戳子目录
            subdirs = sorted([d for d in glob.glob(os.path.join(exp_dir, '*')) if os.path.isdir(d)], reverse=True)
            for subdir in subdirs:
                candidate = os.path.join(subdir, 'CameraTrajectory.txt')
                if os.path.exists(candidate):
                    traj_file = candidate
                    break
            if not os.path.exists(traj_file):
                # 查找output子目录
                for root, dirs, files in os.walk(exp_dir):
                    if 'CameraTrajectory.txt' in files:
                        traj_file = os.path.join(root, 'CameraTrajectory.txt')
                        break

        # 查找ground truth（在数据集目录中）
        gt_file = os.path.join(dataset_dir, args.gt_file)
        if not os.path.exists(gt_file):
            gt_file = None

        print(f"Evaluating {exp_name}...")
        print(f"  Trajectory: {traj_file}")
        print(f"  Ground truth: {gt_file if gt_file else 'NOT FOUND'}")

        result = parse_trajectory_error_ate(gt_file, traj_file) if gt_file else None

        if result:
            print(f"  RMSE: {result['rmse']:.6f} m")
            print(f"  Mean: {result['mean']:.6f} m")
            print(f"  Median: {result['median']:.6f} m")
            result.update({
                'name': exp_name,
                'morphology': exp['morphology'],
                'pyramid': exp['pyramid'],
                'fb_check': exp['fb_check'],
                'desc': exp['desc']
            })
            results.append(result)
        else:
            print(f"  FAILED or no data")
            results.append({
                'name': exp_name,
                'morphology': exp['morphology'],
                'pyramid': exp['pyramid'],
                'fb_check': exp['fb_check'],
                'desc': exp['desc'],
                'rmse': None
            })
        print()

    # 生成汇总报告
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)

    # 按RMSE排序
    valid_results = [r for r in results if r.get('rmse') is not None]
    valid_results.sort(key=lambda x: x['rmse'])

    print(f"{'Experiment':<15} {'Morph':<6} {'Pyr':<5} {'FB':<4} {'RMSE (m)':<12} {'Description'}")
    print("-" * 70)

    for r in valid_results:
        rmse_str = f"{r['rmse']:.6f}" if r['rmse'] else "N/A"
        print(f"{r['name']:<15} {r['morphology']:<6} {r['pyramid']:<5} {r['fb_check']:<4} {rmse_str:<12} {r['desc']}")

    # 保存CSV
    csv_file = os.path.join(args.output_dir, f'ablation_{args.dataset}_results_{timestamp}.csv')
    with open(csv_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['name', 'morphology', 'pyramid', 'fb_check',
                                                  'rmse', 'mean', 'median', 'std', 'min', 'max',
                                                  'num_matches', 'desc'])
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print()
    print(f"CSV results saved to: {csv_file}")

    # 生成文本报告
    report_file = os.path.join(args.output_dir, f'ablation_{args.dataset}_summary_{timestamp}.txt')
    with open(report_file, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("Ablation Study Results Summary\n")
        f.write("=" * 70 + "\n")
        f.write(f"Dataset: {args.dataset}\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("Strategy Legend:\n")
        f.write("  Morph = Mask Refinement (Morphological Processing)\n")
        f.write("  Pyr   = Adaptive Pyramid Level\n")
        f.write("  FB    = Forward-Backward Consistency Check\n\n")

        f.write("-" * 70 + "\n")
        f.write(f"{'Experiment':<15} {'Morph':<6} {'Pyr':<5} {'FB':<4} {'RMSE (m)':<12} {'Description'}\n")
        f.write("-" * 70 + "\n")

        for r in valid_results:
            rmse_str = f"{r['rmse']:.6f}"
            f.write(f"{r['name']:<15} {r['morphology']:<6} {r['pyramid']:<5} {r['fb_check']:<4} {rmse_str:<12} {r['desc']}\n")

        f.write("-" * 70 + "\n\n")

        # 分析
        if valid_results:
            best = valid_results[0]
            worst = valid_results[-1]
            full = next((r for r in valid_results if r['name'] == 'Ablation_111'), None)

            f.write("Analysis:\n")
            f.write(f"  Best:  {best['name']} with RMSE = {best['rmse']:.6f} m\n")
            f.write(f"  Worst: {worst['name']} with RMSE = {worst['rmse']:.6f} m\n")
            if full:
                f.write(f"  Full (all on): {full['name']} with RMSE = {full['rmse']:.6f} m\n")

            # 计算各个策略的平均贡献
            f.write("\nStrategy Contribution (Average RMSE when enabled):\n")
            for strategy, key in [('Morphology Refine', 'morphology'),
                                   ('Adaptive Pyramid', 'pyramid'),
                                   ('FB Check', 'fb_check')]:
                enabled = [r['rmse'] for r in valid_results if r[key] == 1]
                disabled = [r['rmse'] for r in valid_results if r[key] == 0]
                if enabled and disabled:
                    avg_enabled = np.mean(enabled)
                    avg_disabled = np.mean(disabled)
                    improvement = avg_disabled - avg_enabled
                    sign = "+" if improvement > 0 else ""
                    f.write(f"  {strategy:<20}: avg when OFF={avg_disabled:.6f}, "
                            f"avg when ON={avg_enabled:.6f}, diff={sign}{improvement:.6f}\n")

    print(f"Summary report saved to: {report_file}")

    # 生成图表
    if plt and valid_results:
        plot_file = os.path.join(args.output_dir, f'ablation_{args.dataset}_plot_{timestamp}.png')

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 图1: 柱状图比较
        ax1 = axes[0]
        names = [r['name'].replace('Ablation_', '') for r in results if r.get('rmse') is not None]
        rmses = [r['rmse'] for r in results if r.get('rmse') is not None]
        colors = ['green' if r['name'] == 'Ablation_111' else 'steelblue'
                  for r in results if r.get('rmse') is not None]

        bars = ax1.bar(names, rmses, color=colors)
        ax1.set_xlabel('Experiment')
        ax1.set_ylabel('ATE RMSE (m)')
        ax1.set_title('Ablation Study: ATE RMSE Comparison')
        ax1.tick_params(axis='x', rotation=45)

        # 添加数值标签
        for bar, rmse in zip(bars, rmses):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f'{rmse:.4f}', ha='center', va='bottom', fontsize=8)

        # 图2: 热力图
        ax2 = axes[1]
        strategies = ['Morphology', 'Pyramid', 'FB Check']
        strategy_keys = ['morphology', 'pyramid', 'fb_check']

        # 构建贡献矩阵
        contribution_matrix = []
        for exp in EXPERIMENTS:
            if exp['morphology'] == 0 and exp['pyramid'] == 0 and exp['fb_check'] == 0:
                baseline = next((r['rmse'] for r in valid_results
                                if r['morphology'] == 0 and r['pyramid'] == 0 and r['fb_check'] == 0), None)
                continue

        # 简化的柱状图 - 6个位置，3组(Morphology, Pyramid, FB Check)，每组2根(OFF/ON)
        for i, strategy in enumerate(strategies):
            key = strategy_keys[i]
            on_vals = [r['rmse'] for r in valid_results if r[key] == 1]
            off_vals = [r['rmse'] for r in valid_results if r[key] == 0]
            if on_vals:
                ax2.bar(i * 2, np.mean(off_vals) if off_vals else 0, 0.6, label=f'{strategy} OFF')
                ax2.bar(i * 2 + 0.6, np.mean(on_vals), 0.6, label=f'{strategy} ON')

        ax2.set_xticks([0.3, 2.3, 4.3])
        ax2.set_xticklabels(['Morphology', 'Pyramid', 'FB Check'])
        ax2.set_ylabel('ATE RMSE (m)')
        ax2.set_title('Strategy Comparison (OFF vs ON)')
        ax2.legend(fontsize=7)

        plt.tight_layout()
        plt.savefig(plot_file, dpi=150)
        print(f"Plot saved to: {plot_file}")

    print()
    print("=" * 70)
    print("Evaluation completed!")
    print("=" * 70)

    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
