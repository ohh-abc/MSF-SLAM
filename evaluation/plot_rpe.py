#!/usr/bin/env python3
"""
绘制 RPE 随时间变化的曲线图
背景白色，线条蓝色
使用evo工具计算RPE，然后读取结果绘图
"""

import matplotlib
matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as plt
import argparse
import subprocess
import json
import zipfile
import os
import tempfile

def run_evo_and_get_results(gt_file, est_file, delta=1.0, delta_unit='m'):
    """运行 evo_rpe 并获取结果"""
    # 创建临时文件
    with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp:
        result_file = tmp.name
    
    # 如果文件存在先删除
    if os.path.exists(result_file):
        os.remove(result_file)
    
    cmd = [
        'evo_rpe', 'tum', gt_file, est_file,
        '-d', str(delta), '-u', delta_unit,
        '-r', 'trans_part',
        '--all_pairs',
        '--save_results', result_file
    ]
    
    env = os.environ.copy()
    env['QT_QPA_PLATFORM'] = 'offscreen'
    
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    
    if not os.path.exists(result_file):
        print("Error running evo_rpe:")
        print(result.stderr)
        return None, None, None
    
    # 解析结果
    with zipfile.ZipFile(result_file, 'r') as z:
        with z.open('stats.json') as f:
            stats = json.load(f)
        with z.open('error_array.npy') as f:
            errors = np.load(f)
        with z.open('seconds_from_start.npy') as f:
            seconds = np.load(f)
    
    # 清理临时文件
    os.remove(result_file)
    
    return seconds, errors, stats

def plot_rpe(seconds, errors, stats, output_file, title='RPE Translation Error'):
    """绘制 RPE 图"""
    if len(seconds) == 0:
        print("No RPE data to plot!")
        return
    
    rmse = stats['rmse']
    mean_err = stats['mean']
    
    # 排序（按时间）
    sorted_idx = np.argsort(seconds)
    seconds = seconds[sorted_idx]
    errors = errors[sorted_idx]
    
    # 创建图 - 白色背景
    fig, ax = plt.subplots(figsize=(10, 6), facecolor='white')
    ax.set_facecolor('white')
    
    # 绘制误差曲线 - 蓝色
    ax.plot(seconds, errors, color='blue', linewidth=1.0, label='RPE')
    
    # 绘制统计线
    ax.axhline(y=rmse, color='red', linestyle='--', linewidth=1.2, label=f'RMSE: {rmse:.4f} m')
    ax.axhline(y=mean_err, color='green', linestyle='-.', linewidth=1.2, label=f'Mean: {mean_err:.4f} m')
    
    # 设置标签
    ax.set_xlabel('Time [s]', fontsize=12)
    ax.set_ylabel('Translational Error [m]', fontsize=12)
    ax.set_title(title, fontsize=14)
    
    # 图例
    ax.legend(loc='upper right', fontsize=10)
    
    # 设置边框颜色
    for spine in ax.spines.values():
        spine.set_color('black')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, facecolor='white', edgecolor='none', bbox_inches='tight')
    plt.close()
    
    print(f"Plot saved to: {output_file}")

def main():
    parser = argparse.ArgumentParser(description='Plot RPE over time (using evo)')
    parser.add_argument('groundtruth', help='Ground truth trajectory file')
    parser.add_argument('estimated', help='Estimated trajectory file')
    parser.add_argument('-d', '--delta', type=float, default=1.0, help='Delta value (default: 1.0)')
    parser.add_argument('-u', '--delta_unit', default='m', choices=['f', 'm', 'd', 'r'], 
                        help='Delta unit: f=frames, m=meters, d=degrees, r=radians (default: m)')
    parser.add_argument('-o', '--output', default='rpe_plot.png', help='Output plot file (default: rpe_plot.png)')
    parser.add_argument('--title', default='RPE Translation Error', help='Plot title')
    
    args = parser.parse_args()
    
    print(f"Computing RPE with delta={args.delta} {args.delta_unit} using evo...")
    seconds, errors, stats = run_evo_and_get_results(
        args.groundtruth, args.estimated, args.delta, args.delta_unit)
    
    if seconds is None:
        print("Failed to compute RPE!")
        return
    
    print(f"Found {len(errors)} RPE pairs")
    print(f"\nStatistics:")
    print(f"  RMSE: {stats['rmse']:.6f} m")
    print(f"  Mean: {stats['mean']:.6f} m")
    print(f"  Std:  {stats['std']:.6f} m")
    print(f"  Min:  {stats['min']:.6f} m")
    print(f"  Max:  {stats['max']:.6f} m")
    
    plot_rpe(seconds, errors, stats, args.output, args.title)

if __name__ == '__main__':
    main()
