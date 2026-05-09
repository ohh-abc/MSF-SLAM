#!/usr/bin/env python3
# Software License Agreement (BSD License)
#
# Copyright (c) 2013, Juergen Sturm, TUM
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above
#    copyright notice, this list of conditions and the following
#    disclaimer in the documentation and/or other materials provided
#    with the distribution.
#  * Neither the name of TUM nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES,
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

"""
This script computes the Relative Pose Error (RPE) from ground truth and
estimated trajectories.

The RPE measures the error between relative motions.  For each pair of
timestamps (i, j) it compares the relative transformation T_i^(-1) * T_j
from the estimated trajectory with the same relative transformation from
the ground truth trajectory.

Two evaluation modes are supported:
  --fixed_delta  Compare each pose with the pose delta units later (default).
                 This is used to measure drift per second / per metre.
  --max_pairs    Randomly sample up to N pose pairs from all possible pairs.
                 This gives a comprehensive picture of the error distribution.
"""

import sys
import numpy
import argparse

try:
    import associate
except ImportError:
    sys.stderr.write("ERROR: associate.py must be in the same directory.\n")
    sys.exit(1)


# ─── SE(3) utilities ──────────────────────────────────────────────────────────

def quat_to_rot(quat):
    """
    Convert quaternion [qx qy qz qw] to 3x3 rotation matrix.
    """
    qx, qy, qz, qw = quat
    return numpy.array([
        [1 - 2*(qy**2 + qz**2),     2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [    2*(qx*qy + qz*qw), 1 - 2*(qx**2 + qz**2),     2*(qy*qz - qx*qw)],
        [    2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw), 1 - 2*(qx**2 + qy**2)],
    ])


def rot_to_euler(R):
    """Convert 3x3 rotation matrix to Euler angles [roll, pitch, yaw] in radians."""
    pitch = numpy.arcsin(-R[2, 0])
    if abs(numpy.cos(pitch)) > 1e-6:
        roll  = numpy.arctan2( R[2, 1],  R[2, 2])
        yaw   = numpy.arctan2( R[1, 0],  R[0, 0])
    else:
        roll = 0.0
        yaw  = numpy.arctan2(-R[0, 1], R[1, 1])
    return numpy.array([roll, pitch, yaw])


def pose_from_line(parts):
    """
    Parse a TUM trajectory line into a 4x4 SE(3) matrix.
    Line format: tx ty tz qx qy qz qw
    """
    tx, ty, tz, qx, qy, qz, qw = (float(x) for x in parts[:7])
    R = quat_to_rot([qx, qy, qz, qw])
    t = numpy.array([tx, ty, tz])
    T = numpy.eye(4)
    T[:3, :3] = R
    T[:3, 3]  = t
    return T


def relative_pose_error(T_gt_ij, T_est_ij):
    """
    Compute the relative pose error between a ground-truth relative motion
    and an estimated relative motion.

    The error is defined as T_err = T_gt_ij^(-1) * T_est_ij.
    The translational component is ||t_err||.
    The rotational component is the angle of the rotation part (in degrees).

    Returns:
        trans_error  -- translational error in metres
        rot_error    -- rotational error in degrees
    """
    T_gt_inv  = numpy.linalg.inv(T_gt_ij)
    T_err     = T_gt_inv @ T_est_ij

    trans_error = float(numpy.linalg.norm(T_err[:3, 3]))

    # Rotation angle from the rotation matrix (in radians)
    rot_error_rad = numpy.arccos(
        max(-1.0, min(1.0, (numpy.trace(T_err[:3, :3]) - 1) / 2))
    )
    rot_error_deg = numpy.degrees(rot_error_rad)

    return trans_error, rot_error_deg


def fixed_delta_pairs(poses, stamps, delta, delta_unit, max_pairs=10000):
    """
    Generate pairs (i, j) where j is approximately delta units after i.

    delta_unit:
        'f'  -- frames (integer index difference)
        's'  -- seconds (time difference)
        'm'  -- metres (path length traversed)
        'd'  -- degrees (accumulated rotation angle)
        'r'  -- radians
    """
    n = len(poses)
    pairs = []

    if delta_unit == "f":
        # Delta in number of frames
        delta_int = int(round(delta))
        for i in range(n - delta_int):
            pairs.append((i, i + delta_int))
    else:
        # Delta in time / path length / angle
        # Compute cumulative path length for 'm' unit
        cumdist = [0.0]
        for i in range(1, n):
            dt = stamps[i] - stamps[i - 1]
            dx = numpy.linalg.norm(poses[i][:3, 3] - poses[i - 1][:3, 3])
            cumdist.append(cumdist[-1] + dx)

        cumangle = [0.0]
        for i in range(1, n):
            R_i = poses[i - 1][:3, :3]
            R_j = poses[i][:3, :3]
            R_rel = R_j @ R_i.T
            angle = numpy.arccos(max(-1.0, min(1.0, (numpy.trace(R_rel) - 1) / 2)))
            cumangle.append(cumangle[-1] + angle)

        for i in range(n):
            target = None
            if delta_unit == "s":
                target = stamps[i] + delta
            elif delta_unit == "m":
                target = cumdist[i] + delta
            elif delta_unit in ("d", "rad"):
                target = cumangle[i] + delta

            if target is not None:
                # Binary search for closest j
                ref = stamps if delta_unit == "s" else (cumdist if delta_unit == "m" else cumangle)
                j = i + 1
                best_diff = float("inf")
                best_j = -1
                while j < n and ref[j] - ref[i] <= target + 1e-6:
                    diff = abs(ref[j] - target)
                    if diff < best_diff:
                        best_diff = diff
                        best_j = j
                    j += 1
                if best_j > i:
                    pairs.append((i, best_j))

    # Limit to max_pairs if specified
    if max_pairs > 0 and len(pairs) > max_pairs:
        indices = numpy.random.choice(len(pairs), max_pairs, replace=False)
        pairs = [pairs[k] for k in indices]

    return pairs


def all_pairs(poses, stamps, max_pairs):
    """
    Generate all possible pairs, optionally limited to max_pairs.
    """
    n = len(poses)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if max_pairs > 0 and len(pairs) > max_pairs:
        indices = numpy.random.choice(len(pairs), max_pairs, replace=False)
        pairs = [pairs[k] for k in indices]
    return pairs


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute the Relative Pose Error (RPE) between two trajectories."
    )
    parser.add_argument(
        "first_file",
        help="ground truth trajectory (format: timestamp tx ty tz qx qy qz qw)",
    )
    parser.add_argument(
        "second_file",
        help="estimated trajectory (format: timestamp tx ty tz qx qy qz qw)",
    )
    parser.add_argument(
        "--max_pairs",
        help="maximum number of pose comparisons (default: 10000, 0 = disable)",
        default=10000,
        type=int,
    )
    parser.add_argument(
        "--fixed_delta",
        help="use fixed-delta mode (compare pose with delta-unit-later pose)",
        action="store_true",
    )
    parser.add_argument(
        "--delta",
        help="delta for evaluation (default: 1.0)",
        default=1.0,
        type=float,
    )
    parser.add_argument(
        "--delta_unit",
        help="unit of delta: f=frames, s=seconds, m=metres, d=degrees, r=radians (default: s)",
        default="s",
        choices=["f", "s", "m", "d", "r"],
    )
    parser.add_argument(
        "--offset",
        help="time offset between ground-truth and estimated trajectory (default: 0.0)",
        default=0.0,
        type=float,
    )
    parser.add_argument(
        "--scale",
        help="scaling factor for the estimated trajectory (default: 1.0)",
        default=1.0,
        type=float,
    )
    parser.add_argument(
        "--save",
        help="save evaluation results to a text file",
        metavar="FILE",
    )
    parser.add_argument(
        "--plot",
        help="save RPE plot to FILE.png",
        metavar="FILE",
    )
    parser.add_argument(
        "--verbose",
        help="print all statistics",
        action="store_true",
    )
    args = parser.parse_args()

    first_list  = associate.read_file_list(args.first_file)
    second_list = associate.read_file_list(args.second_file)

    if not first_list or not second_list:
        sys.exit("Error: failed to load trajectory files.")

    matches = associate.associate(
        first_list, second_list, args.offset, float("inf")
    )
    if len(matches) < 2:
        sys.exit("Not enough matching pose pairs found.")

    # Build matched pose arrays
    gt_poses  = []
    est_poses = []
    stamps    = []

    for gt_stamp, est_stamp in matches:
        gt_parts  = first_list[gt_stamp]
        est_parts = second_list[est_stamp]

        T_gt  = pose_from_line(gt_parts)
        T_est = pose_from_line(est_parts)
        # Apply scale to estimated translation (for monocular)
        T_est[:3, 3] *= args.scale

        gt_poses.append(T_gt)
        est_poses.append(T_est)
        stamps.append(gt_stamp)

    gt_poses  = numpy.array(gt_poses,  dtype=object)
    est_poses = numpy.array(est_poses, dtype=object)
    stamps    = numpy.array(stamps)

    # Generate pose pairs
    if args.fixed_delta:
        pairs = fixed_delta_pairs(
            est_poses, stamps, args.delta, args.delta_unit, args.max_pairs
        )
    else:
        pairs = all_pairs(est_poses, stamps, args.max_pairs)

    if not pairs:
        sys.exit("No pose pairs generated with given delta/unit settings.")

    # Compute RPE for each pair
    trans_errors = []
    rot_errors  = []
    pair_stamps = []  # (t_i, t_j) for plotting

    for i, j in pairs:
        T_gt_rel  = numpy.linalg.inv(gt_poses[i])  @ gt_poses[j]
        T_est_rel = numpy.linalg.inv(est_poses[i]) @ est_poses[j]

        t_err, r_err = relative_pose_error(T_gt_rel, T_est_rel)
        trans_errors.append(t_err)
        rot_errors.append(r_err)
        pair_stamps.append((stamps[i], stamps[j]))

    trans_errors = numpy.array(trans_errors)
    rot_errors   = numpy.array(rot_errors)
    pair_stamps  = numpy.array(pair_stamps)

    # Statistics
    trans_rmse = numpy.sqrt(numpy.mean(trans_errors ** 2))
    trans_mean = numpy.mean(trans_errors)
    trans_std  = numpy.std(trans_errors)
    trans_min  = numpy.min(trans_errors)
    trans_max  = numpy.max(trans_errors)
    trans_med  = numpy.median(trans_errors)

    rot_rmse = numpy.sqrt(numpy.mean(rot_errors ** 2))
    rot_mean = numpy.mean(rot_errors)
    rot_std  = numpy.std(rot_errors)
    rot_min  = numpy.min(rot_errors)
    rot_max  = numpy.max(rot_errors)
    rot_med  = numpy.median(rot_errors)

    if args.verbose:
        print("compared_pose_pairs %d pairs" % len(pairs))
        print("translational_error.rmse %f m" % trans_rmse)
        print("translational_error.mean %f m" % trans_mean)
        print("translational_error.median %f m" % trans_med)
        print("translational_error.std %f m" % trans_std)
        print("translational_error.min %f m" % trans_min)
        print("translational_error.max %f m" % trans_max)
        print("rotational_error.rmse %f deg" % rot_rmse)
        print("rotational_error.mean %f deg" % rot_mean)
        print("rotational_error.median %f deg" % rot_med)
        print("rotational_error.std %f deg" % rot_std)
        print("rotational_error.min %f deg" % rot_min)
        print("rotational_error.max %f deg" % rot_max)
    else:
        print("%.6f,%.6f" % (trans_rmse, rot_rmse))

    # Save results
    if args.save:
        lines = [
            "%.6f %.6f %.6f %.6f %.6f"
            % (pair_stamps[k][0], pair_stamps[k][1],
               trans_errors[k], rot_errors[k], pair_stamps[k][1] - pair_stamps[k][0])
            for k in range(len(pairs))
        ]
        header = (
            "# Relative Pose Error results\n"
            "# format: stamp_i stamp_j trans_error[m] rot_error[deg] delta_time[s]\n"
        )
        with open(args.save, "w") as f:
            f.write(header + "\n".join(lines) + "\n")

    # Plot RPE over time
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8),
                                        sharex=True, facecolor="white")

        t_start = pair_stamps[:, 0]
        if args.fixed_delta:
            label = (
                r"$\Delta$ = %.1f %s  |  "
                % (args.delta, args.delta_unit)
                + r"RMSE$_{t}$ = %.4f m  |  "
                % trans_rmse
                + r"RMSE$_{r}$ = %.4f$^\circ$"
                % rot_rmse
            )
        else:
            label = "RMSE_t = %.4f m  RMSE_r = %.4f deg" % (trans_rmse, rot_rmse)

        # Sort by time
        order = numpy.argsort(t_start)
        t_start = t_start[order]
        trans_errors_s = trans_errors[order]
        rot_errors_s   = rot_errors[order]

        # Translational error
        ax1.plot(t_start, trans_errors_s, "b-", linewidth=0.8, alpha=0.8)
        ax1.axhline(trans_rmse, color="r", linestyle="--", linewidth=1.2,
                   label="RMSE = %.4f m" % trans_rmse)
        ax1.axhline(trans_mean, color="g", linestyle="-.", linewidth=1.0,
                   label="Mean = %.4f m" % trans_mean)
        ax1.set_ylabel("Translational Error [m]", fontsize=11)
        ax1.set_title("Relative Pose Error (RPE)" + (" — " + label if args.fixed_delta else ""), fontsize=12)
        ax1.legend(loc="upper right", fontsize=9)
        ax1.grid(True, alpha=0.3)
        ax1.set_facecolor("#f9f9f9")

        # Rotational error
        ax2.plot(t_start, rot_errors_s, "b-", linewidth=0.8, alpha=0.8)
        ax2.axhline(rot_rmse, color="r", linestyle="--", linewidth=1.2,
                    label="RMSE = %.4f deg" % rot_rmse)
        ax2.axhline(rot_mean, color="g", linestyle="-.", linewidth=1.0,
                    label="Mean = %.4f deg" % rot_mean)
        ax2.set_xlabel("Time [s]", fontsize=11)
        ax2.set_ylabel("Rotational Error [deg]", fontsize=11)
        ax2.legend(loc="upper right", fontsize=9)
        ax2.grid(True, alpha=0.3)
        ax2.set_facecolor("#f9f9f9")

        fig.tight_layout()
        fig.savefig(args.plot, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("RPE plot saved to: " + args.plot)
