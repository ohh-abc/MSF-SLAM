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
This script computes the absolute trajectory error (ATE) from the ground truth
trajectory and the estimated trajectory.

It aligns the two trajectories using Horn's closed-form method (rigid body
transformation: rotation + translation only, no scale), then computes the
translational RMSE / mean / median / std / min / max.

Use this for RGB-D SLAM where scale is known.  For monocular SLAM, use
evaluate_ate_scale.py which also estimates a scale factor.
"""

import sys
import numpy
import argparse
import os

try:
    import associate
except ImportError:
    sys.stderr.write("ERROR: associate.py must be in the same directory.\n")
    sys.exit(1)


def align(model, data):
    """
    Align two trajectories using the method of Horn (closed-form, rigid body).

    Input:
        model -- first trajectory (3 x N), used as reference
        data  -- second trajectory (3 x N), will be transformed to align with model

    Output:
        rot       -- rotation matrix (3 x 3)
        trans     -- translation vector (3 x 1)
        trans_error -- translational error per point (1 x N, in metres)
    """
    numpy.set_printoptions(precision=6, suppress=True)

    model_zerocentered = model - model.mean(axis=1, keepdims=True)
    data_zerocentered = data - data.mean(axis=1, keepdims=True)

    # Cross-covariance matrix
    W = model_zerocentered @ data_zerocentered.T

    U, _, Vh = numpy.linalg.svd(W)
    S = numpy.eye(3)
    if numpy.linalg.det(U) * numpy.linalg.det(Vh) < 0:
        S[2, 2] = -1
    rot = U @ S @ Vh

    # Translation: bring centroids into register
    trans = data.mean(axis=1, keepdims=True) - rot @ model.mean(axis=1, keepdims=True)

    # Aligned estimated trajectory
    model_aligned = rot @ model + trans

    # Per-point error
    alignment_error = model_aligned - data
    trans_error = numpy.sqrt(numpy.sum(alignment_error ** 2, axis=0))

    return rot, trans, trans_error


def plot_traj_2d(ax, stamps, traj, style, color, label):
    """
    Plot a 2D top-down (X-Y) trajectory using matplotlib.
    Handles trajectory discontinuities by starting a new segment.
    """
    stamps = sorted(stamps)
    interval = numpy.median([s - t for s, t in zip(stamps[1:], stamps[:-1])])

    x, y = [], []
    last = stamps[0]
    for i, stamp in enumerate(stamps):
        if stamp - last < 2 * interval:
            x.append(traj[i][0])
            y.append(traj[i][1])
        else:
            if x:
                ax.plot(x, y, style, color=color, label=label)
                label = ""
            x, y = [traj[i][0]], [traj[i][1]]
        last = stamp
    if x:
        ax.plot(x, y, style, color=color, label=label)


def plot_traj_3d(ax, stamps, traj, style, color, label):
    """
    Plot a 3D trajectory using matplotlib.
    Handles trajectory discontinuities by starting a new segment.
    """
    stamps = sorted(stamps)
    interval = numpy.median([s - t for s, t in zip(stamps[1:], stamps[:-1])])

    xs, ys, zs = [], [], []
    last = stamps[0]
    for i, stamp in enumerate(stamps):
        if stamp - last < 2 * interval:
            xs.append(traj[i][0])
            ys.append(traj[i][1])
            zs.append(traj[i][2])
        else:
            if xs:
                ax.plot(xs, ys, zs, style, color=color, label=label)
                label = ""
            xs, ys, zs = [traj[i][0]], [traj[i][1]], [traj[i][2]]
        last = stamp
    if xs:
        ax.plot(xs, ys, zs, style, color=color, label=label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute the Absolute Trajectory Error (ATE) between two trajectories."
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
        "--offset",
        help="time offset added to the timestamps of the second file (default: 0.0)",
        default=0.0,
        type=float,
    )
    parser.add_argument(
        "--scale",
        help="scaling factor for the second trajectory (default: 1.0)",
        default=1.0,
        type=float,
    )
    parser.add_argument(
        "--max_difference",
        help="maximally allowed time difference for matching entries (default: 0.02 s)",
        default=0.02,
        type=float,
    )
    parser.add_argument(
        "--save",
        help="save aligned second trajectory (stamp x y z) to a text file",
        metavar="FILE",
    )
    parser.add_argument(
        "--save_associations",
        help="save associated pose pairs (stamp1 x1 y1 z1 stamp2 x2 y2 z2) to a text file",
        metavar="FILE",
    )
    parser.add_argument(
        "--plot",
        help="save trajectory plots to FILE_2d.png and FILE_3d.png",
        metavar="FILE_BASE",
    )
    parser.add_argument(
        "--verbose",
        help="print all statistics (RMSE, mean, median, std, min, max)",
        action="store_true",
    )
    args = parser.parse_args()

    # Load trajectories
    first_list = associate.read_file_list(args.first_file)
    second_list = associate.read_file_list(args.second_file)

    if not first_list or not second_list:
        sys.exit("Error: failed to load trajectory files.")

    # Associate by timestamp
    matches = associate.associate(
        first_list, second_list, args.offset, args.max_difference
    )
    if len(matches) < 2:
        sys.exit(
            "Couldn't find matching timestamp pairs between groundtruth and "
            "estimated trajectory! Did you choose the correct sequence?"
        )

    # Extract matched XYZ positions
    first_xyz = numpy.array(
        [[float(v) for v in first_list[a][0:3]] for a, _ in matches]
    ).T  # (3, N)
    second_xyz = numpy.array(
        [[float(v) * args.scale for v in second_list[b][0:3]] for _, b in matches]
    ).T  # (3, N)

    # Align: rigid body transformation only (no scale for RGB-D)
    rot, trans, trans_error = align(second_xyz, first_xyz)

    # Full aligned second trajectory (all timestamps in second_list)
    second_stamps = sorted(second_list.keys())
    second_xyz_full = numpy.array(
        [[float(v) * args.scale for v in second_list[s][0:3]] for s in second_stamps]
    ).T
    second_xyz_full_aligned = rot @ second_xyz_full + trans

    # For --save: full aligned second trajectory
    second_xyz_aligned = rot @ second_xyz + trans

    # For --save_associations: aligned matched pairs
    first_stamps_associated = [a for a, _ in matches]

    # Compute statistics
    rmse = numpy.sqrt(numpy.mean(trans_error ** 2))
    mean_err = numpy.mean(trans_error)
    median_err = numpy.median(trans_error)
    std_err = numpy.std(trans_error)
    min_err = numpy.min(trans_error)
    max_err = numpy.max(trans_error)
    max_idx = int(numpy.argmax(trans_error))

    if args.verbose:
        print("compared_pose_pairs %d pairs" % len(trans_error))
        print("absolute_translational_error.rmse %f m" % rmse)
        print("absolute_translational_error.mean %f m" % mean_err)
        print("absolute_translational_error.median %f m" % median_err)
        print("absolute_translational_error.std %f m" % std_err)
        print("absolute_translational_error.min %f m" % min_err)
        print("absolute_translational_error.max %f m" % max_err)
        print("max_index %d" % max_idx)
    else:
        # Default output: RMSE only
        print("%.6f" % rmse)

    # Save aligned trajectory
    if args.save:
        lines = [
            "%.6f %.6f %.6f %.6f" % (stamp, x, y, z)
            for stamp, (x, y, z) in zip(second_stamps, second_xyz_full_aligned.T)
        ]
        with open(args.save, "w") as f:
            f.write("\n".join(lines) + "\n")

    # Save associated pairs
    if args.save_associations:
        lines = [
            "%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f"
            % (a, x1, y1, z1, b, x2, y2, z2)
            for (a, b), (x1, y1, z1), (x2, y2, z2) in zip(
                matches,
                first_xyz.T,
                second_xyz_aligned.T,
            )
        ]
        with open(args.save_associations, "w") as f:
            f.write("\n".join(lines) + "\n")

    # Plotting
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D

        base, ext = os.path.splitext(args.plot)
        if not ext:
            ext = ".png"
        plot_2d_path = base + "_2d" + ext
        plot_3d_path = base + "_3d" + ext

        first_stamps_all = sorted(first_list.keys())
        first_xyz_full = numpy.array(
            [[float(v) for v in first_list[s][0:3]] for s in first_stamps_all]
        ).T

        # ── 2D top-down (X-Y) ────────────────────────────────────────────────
        fig2d, ax2d = plt.subplots(figsize=(8, 8))
        plot_traj_2d(
            ax2d, first_stamps_all, first_xyz_full.T,
            "-", "black", "ground truth"
        )
        plot_traj_2d(
            ax2d, second_stamps, second_xyz_full_aligned.T,
            "-", "blue", "estimated"
        )
        # Difference segments
        label = "error"
        for (a, _), (x1, y1, z1), (x2, y2, z2) in zip(
            matches,
            first_xyz.T,
            second_xyz_aligned.T,
        ):
            ax2d.plot(
                [x1, x2], [y1, y2], "-", color="red", linewidth=0.6, label=label
            )
            label = ""
        ax2d.legend(loc="upper right")
        ax2d.set_xlabel("x [m]")
        ax2d.set_ylabel("y [m]")
        ax2d.set_title("Absolute Trajectory Error (ATE) — X-Y Plane")
        ax2d.axis("equal")
        ax2d.grid(True, alpha=0.3)
        fig2d.tight_layout()
        fig2d.savefig(plot_2d_path, dpi=150, bbox_inches="tight")
        plt.close(fig2d)
        print("2D plot saved to: " + plot_2d_path)

        # ── 3D view ──────────────────────────────────────────────────────────
        fig3d = plt.figure(figsize=(10, 8))
        ax3d = fig3d.add_subplot(111, projection="3d")
        plot_traj_3d(
            ax3d, first_stamps_all, first_xyz_full.T,
            "-", "black", "ground truth"
        )
        plot_traj_3d(
            ax3d, second_stamps, second_xyz_full_aligned.T,
            "-", "blue", "estimated"
        )
        # Error segments
        label = "error"
        for (a, _), (x1, y1, z1), (x2, y2, z2) in zip(
            matches,
            first_xyz.T,
            second_xyz_aligned.T,
        ):
            ax3d.plot(
                [x1, x2], [y1, y2], [z1, z2],
                "-", color="red", linewidth=0.6, label=label
            )
            label = ""
        ax3d.legend(loc="upper left")
        ax3d.set_xlabel("x [m]")
        ax3d.set_ylabel("y [m]")
        ax3d.set_zlabel("z [m]")
        ax3d.set_title("Absolute Trajectory Error (ATE) — 3D View")
        fig3d.tight_layout()
        fig3d.savefig(plot_3d_path, dpi=150, bbox_inches="tight")
        plt.close(fig3d)
        print("3D plot saved to: " + plot_3d_path)
