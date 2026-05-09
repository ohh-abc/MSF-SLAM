#!/usr/bin/env python3
"""
batch_evaluate.py
=================
批量评估 ATE 和 RPE，支持 TUM RGB-D 和 Bonn 数据集。

用法:
    python3 batch_evaluate.py [--output-dir DIR] [--runs DIR] [--plot]

    --output-dir  存放评估结果的目录（默认: evaluation_results）
    --runs        output/ 下按时间戳存储的运行结果（默认: output/）
    --plot        生成轨迹图和 RPE 图

数据目录结构:
    dataset/
        rgbd_dataset_freiburg3_walking_halfsphere/  groundtruth.txt
        rgbd_dataset_freiburg3_walking_rpy/         groundtruth.txt
        rgbd_dataset_freiburg3_walking_xyz/         groundtruth.txt
        rgbd_bonn_crowd2/                          groundtruth.txt
        rgbd_bonn_moving_nonobstructing_box/        groundtruth.txt
        rgbd_bonn_person_tracking2/                 groundtruth.txt

    output/
        YYYYMMDD_HHMMSS/
            CameraTrajectory.txt
            KeyFrameTrajectory.txt

运行示例:
    python3 evaluation/batch_evaluate.py
    python3 evaluation/batch_evaluate.py --runs output/ --plot
"""

import argparse
import os
import sys
import datetime
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import associate

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
EVAL_DIR   = SCRIPT_DIR.parent   # MSF-SLAM_base


def find_dataset_for_run(run_dir):
    """Match a run output directory to its dataset by timestamp range overlap."""
    traj = os.path.join(run_dir, "CameraTrajectory.txt")
    if not os.path.exists(traj):
        return None

    est = associate.read_file_list(traj)
    if not est:
        return None

    est_ts = sorted(est.keys())
    est_start, est_end = est_ts[0], est_ts[-1]

    best = None
    best_overlap = 0.0

    for ds_name in os.listdir(EVAL_DIR / "dataset"):
        gt_file = EVAL_DIR / "dataset" / ds_name / "groundtruth.txt"
        if not gt_file.exists():
            continue
        gt = associate.read_file_list(str(gt_file))
        if not gt:
            continue
        gt_ts = sorted(gt.keys())
        gt_start, gt_end = gt_ts[0], gt_ts[-1]

        # Compute overlap between [est_start, est_end] and [gt_start, gt_end]
        overlap_start = max(est_start, gt_start)
        overlap_end   = min(est_end,   gt_end)
        overlap = max(0.0, overlap_end - overlap_start)

        if overlap > best_overlap:
            best_overlap = overlap
            best = ds_name

    # Accept only if there is meaningful overlap (> 1 second)
    if best_overlap < 1.0:
        return None
    return best


def auto_detect_offset(gt_file, est_file):
    """
    Automatically detect the time offset between ground truth and estimated trajectories.
    Uses the first-appearing timestamps from both files.
    Returns (offset, num_matches) where offset = EST - GT.
    """
    gt = associate.read_file_list(gt_file)
    est = associate.read_file_list(est_file)
    if not gt or not est:
        return 0.0, 0

    gt_ts = sorted(gt.keys())
    est_ts = sorted(est.keys())

    # The SLAM system timestamps start from the OS clock at runtime,
    # while ground truth timestamps are the capture clock.
    # Auto-offset: offset = EST_first - GT_first (approx).
    # Then: associate() uses abs(gt - (est + offset)) < max_diff
    # which becomes abs(gt - EST_first) < max_diff
    offset = est_ts[0] - gt_ts[0]
    matches = associate.associate(gt, est, offset, 0.02)
    return offset, len(matches)


def run_ate(gt_file, est_file, scale=1.0, offset=0.0):
    """Compute ATE using evaluate_ate.align() directly."""
    import numpy as np
    gt  = associate.read_file_list(gt_file)
    est = associate.read_file_list(est_file)
    if not gt or not est:
        return None, {"error": "failed to load files"}

    matches = associate.associate(gt, est, offset, 0.02)
    if len(matches) < 2:
        return None, {"error": "no matching pairs"}

    first_xyz = np.array(
        [[float(v) for v in gt[a][0:3]] for a, _ in matches]
    ).T
    second_xyz = np.array(
        [[float(v) * scale for v in est[b][0:3]] for _, b in matches]
    ).T

    # Align: rigid body (no scale for RGB-D)
    first_mean = first_xyz.mean(axis=1, keepdims=True)
    second_mean = second_xyz.mean(axis=1, keepdims=True)
    fc = first_xyz - first_mean
    sc = second_xyz - second_mean
    W = fc @ sc.T
    U, _, Vh = np.linalg.svd(W)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vh) < 0:
        S[2, 2] = -1
    rot = U @ S @ Vh
    trans = first_mean - rot @ second_mean
    aligned = rot @ second_xyz + trans
    err = np.sqrt(np.sum((aligned - first_xyz) ** 2, axis=0))

    rmse = float(np.sqrt(np.mean(err ** 2)))
    stats = {
        "absolute_translational_error.rmse": rmse,
        "absolute_translational_error.mean": float(np.mean(err)),
        "absolute_translational_error.median": float(np.median(err)),
        "absolute_translational_error.std": float(np.std(err)),
        "absolute_translational_error.min": float(np.min(err)),
        "absolute_translational_error.max": float(np.max(err)),
    }
    return rmse, stats


def run_rpe(gt_file, est_file, delta=1.0, delta_unit="m",
            fixed_delta=True, offset=0.0):
    """Compute RPE using evaluate_rpe functions directly."""
    from evaluate_rpe import (
        pose_from_line, relative_pose_error, fixed_delta_pairs, all_pairs
    )
    import numpy as np

    gt  = associate.read_file_list(gt_file)
    est = associate.read_file_list(est_file)
    if not gt or not est:
        return None, None, {"error": "failed to load files"}

    matches = associate.associate(gt, est, offset, float("inf"))
    if len(matches) < 2:
        return None, None, {"error": "no matching pairs"}

    # Build matched poses
    gt_poses, est_poses, stamps = [], [], []
    for gs, es in matches:
        gt_poses.append(pose_from_line(gt[gs]))
        est_poses.append(pose_from_line(est[es]))
        stamps.append(gs)

    if fixed_delta:
        pairs = fixed_delta_pairs(est_poses, stamps, delta, delta_unit, 10000)
    else:
        pairs = all_pairs(est_poses, stamps, 10000)

    if not pairs:
        return None, None, {"error": "no pose pairs generated"}

    t_errs, r_errs = [], []
    for i, j in pairs:
        tr, rr = relative_pose_error(
            np.linalg.inv(gt_poses[i]) @ gt_poses[j],
            np.linalg.inv(est_poses[i]) @ est_poses[j],
        )
        t_errs.append(tr)
        r_errs.append(rr)

    t_errs, r_errs = np.array(t_errs), np.array(r_errs)
    t_rmse = float(np.sqrt(np.mean(t_errs ** 2)))
    r_rmse = float(np.sqrt(np.mean(r_errs ** 2)))
    stats = {
        "translational_error.rmse": t_rmse,
        "translational_error.mean": float(np.mean(t_errs)),
        "rotational_error.rmse": r_rmse,
        "rotational_error.mean": float(np.mean(r_errs)),
    }
    return t_rmse, r_rmse, stats


def main():
    parser = argparse.ArgumentParser(description="Batch evaluate SLAM trajectories.")
    parser.add_argument(
        "--runs",
        default=str(EVAL_DIR / "output"),
        help="Directory containing timestamped run output folders",
    )
    parser.add_argument(
        "--output-dir",
        default="evaluation_results",
        help="Directory to save evaluation results",
    )
    parser.add_argument(
        "--plot", action="store_true",
        help="Generate trajectory plots and RPE plots",
    )
    parser.add_argument(
        "--ate-only", action="store_true",
        help="Only compute ATE (skip RPE)",
    )
    args = parser.parse_args()

    runs_dir   = pathlib.Path(args.runs)
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  MSF-SLAM Batch Evaluation")
    print("=" * 70)
    print(f"  Runs dir : {runs_dir}")
    print(f"  Output   : {output_dir}")
    print(f"  Plot     : {'yes' if args.plot else 'no'}")
    print()

    # Find all run directories
    run_dirs = sorted(
        [d for d in runs_dir.iterdir() if d.is_dir() and d.name[0].isdigit()],
        key=lambda d: d.name
    )
    if not run_dirs:
        print("No run output directories found in", runs_dir)
        sys.exit(1)

    # Header
    header = (
        "%-30s  %-45s  %s\n"
        % ("Run", "Dataset", "ATE RMSE [m]")
    )
    if not args.ate_only:
        header += "%-30s  %-45s  %s\n" % ("", "", "RPE trans [m]")
    print(header)
    print("-" * 120)

    summary_lines = []
    csv_lines = ["run,dataset,ate_rmse,ate_mean,ate_median,ate_std,rpe_trans_rmse,rpe_rot_rmse,scale"]

    for run_dir in run_dirs:
        traj_file = run_dir / "CameraTrajectory.txt"
        if not traj_file.exists():
            print("%-30s  %-45s  [no trajectory]\n" % (run_dir.name, ""))
            continue

        dataset = find_dataset_for_run(run_dir)
        if dataset is None:
            print("%-30s  %-45s  [unknown dataset]\n" % (run_dir.name, ""))
            continue

        gt_file = EVAL_DIR / "dataset" / dataset / "groundtruth.txt"
        if not gt_file.exists():
            print("%-30s  %-45s  [no groundtruth]\n" % (run_dir.name, dataset))
            continue

        # Auto-detect time offset between GT and EST timestamps
        offset, n_matches = auto_detect_offset(str(gt_file), str(traj_file))
        if n_matches < 10:
            print("%-30s  %-45s  [no timestamp overlap: %d matches]\n" % (run_dir.name, dataset, n_matches))
            continue

        print("%-30s  %-45s  (offset=%+.3f s, %d pairs)  "
              % (run_dir.name, dataset, offset, n_matches), end="", flush=True)

        row = {
            "run": run_dir.name,
            "dataset": dataset,
        }

        # ── ATE ────────────────────────────────────────────────────────────
        ate_rmse, ate_stats = run_ate(
            str(gt_file), str(traj_file), scale=1.0, offset=offset
        )

        plot_prefix = str(output_dir / (run_dir.name + "_ate"))
        if ate_rmse is not None:
            ate_stats_str = "%.4f" % ate_rmse
            row["ate_rmse"]    = ate_rmse
            row["ate_mean"]    = ate_stats.get("absolute_translational_error.mean", 0)
            row["ate_median"]  = ate_stats.get("absolute_translational_error.median", 0)
            row["ate_std"]     = ate_stats.get("absolute_translational_error.std", 0)
            row["ate_min"]     = ate_stats.get("absolute_translational_error.min", 0)
            row["ate_max"]     = ate_stats.get("absolute_translational_error.max", 0)
            print(ate_stats_str, end="  ")

            if args.plot:
                import subprocess
                subprocess.run([
                    sys.executable,
                    str(EVAL_DIR / "evaluation" / "evaluate_ate.py"),
                    str(gt_file), str(traj_file),
                    "--offset", str(offset),
                    "--plot", plot_prefix,
                    "--save", str(output_dir / (run_dir.name + "_aligned.txt")),
                ], capture_output=True)
        else:
            ate_stats_str = "ERR"
            row["ate_rmse"] = row["ate_mean"] = row["ate_median"] = row["ate_std"] = 0.0
            print("ATE_ERR", end="  ")

        # ── RPE ────────────────────────────────────────────────────────────
        if not args.ate_only:
            rpe_t, rpe_r, rpe_stats = run_rpe(
                str(gt_file), str(traj_file),
                delta=1.0, delta_unit="m", fixed_delta=True, offset=offset
            )

            if rpe_t is not None:
                rpe_stats_str = "%.4f / %.3f deg" % (rpe_t, rpe_r)
                row["rpe_trans_rmse"] = rpe_t
                row["rpe_rot_rmse"]   = rpe_r
                print(rpe_stats_str, end="")
            else:
                print("RPE_ERR", end="")
                row["rpe_trans_rmse"] = 0.0
                row["rpe_rot_rmse"]   = 0.0

        print()

        ate_stats_str = "%.4f" % ate_rmse if ate_rmse is not None else "ERR"
        summary_lines.append((run_dir.name, dataset, ate_stats_str))

        def rval(key, default=0.0):
            return row.get(key, default)

        csv_lines.append(
            "%(run)s,%(dataset)s,"
            "%(ate_rmse).6f,%(ate_mean).6f,%(ate_median).6f,%(ate_std).6f,"
            "%(rpe_trans_rmse).6f,%(rpe_rot_rmse).6f"
            % {
                "run": run_dir.name,
                "dataset": dataset,
                "ate_rmse":   rval("ate_rmse"),
                "ate_mean":   rval("ate_mean"),
                "ate_median": rval("ate_median"),
                "ate_std":    rval("ate_std"),
                "rpe_trans_rmse": rval("rpe_trans_rmse"),
                "rpe_rot_rmse":   rval("rpe_rot_rmse"),
            }
        )

    # ── Save summary ────────────────────────────────────────────────────────
    summary_path = output_dir / "summary.txt"
    csv_path     = output_dir / "results.csv"

    with open(summary_path, "w") as f:
        f.write("MSF-SLAM Batch Evaluation Results\n")
        f.write("Generated: %s\n\n" % datetime.datetime.now().isoformat())
        f.write("%-30s  %-45s  ATE RMSE [m]\n" % ("Run", "Dataset"))
        f.write("-" * 90 + "\n")
        for name, dataset, stats in summary_lines:
            f.write("%-30s  %-45s  %s\n" % (name, dataset, stats))
    print()
    print("Summary saved to:", summary_path)

    with open(csv_path, "w") as f:
        f.write("\n".join(csv_lines) + "\n")
    print("CSV saved to    :", csv_path)
    print()
    print("Done.")


if __name__ == "__main__":
    main()
