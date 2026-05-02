#!/usr/bin/env python3
"""
TUM RGB-D Dataset Association Script
=====================================
Generates associations.txt by matching RGB and depth image timestamps.

TUM dataset directory layout expected:
    <dataset_dir>/
        rgb.txt       -- timestamps + relative paths for RGB frames
        depth.txt     -- timestamps + relative paths for depth frames
        rgb/          -- RGB images  (*.png)
        depth/        -- depth images (*.png)

Output format (one line per matched pair):
    <rgb_ts> <rgb_path> <depth_ts> <depth_path>

Usage:
    python3 associate_tum.py <dataset_dir> [options]

    python3 associate_tum.py dataset/rgbd_dataset_freiburg3_walking_xyz
    python3 associate_tum.py dataset/fr3_xyz --max_diff 0.01 -o assoc.txt
    python3 associate_tum.py dataset/fr3_xyz --rgb rgb.txt --depth depth.txt
"""

import argparse
import os
import sys
from pathlib import Path


def read_file_list(filepath: str) -> dict:
    """
    Read a TUM timestamp file.  Lines starting with '#' are comments.
    Returns {timestamp_float: entry_string}.
    """
    entries = {}
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                ts = float(parts[0])
            except ValueError:
                continue
            entries[ts] = parts[1]
    return entries


def associate(first: dict, second: dict, max_difference: float) -> list:
    """
    Match entries from *first* to the nearest entry in *second* within
    max_difference seconds.

    Returns list of (ts1, val1, ts2, val2) sorted by ts1.
    """
    second_sorted = sorted(second.keys())
    matches = []

    import bisect
    for ts1, val1 in sorted(first.items()):
        # Binary search for nearest ts2
        idx = bisect.bisect_left(second_sorted, ts1)
        candidates = []
        if idx < len(second_sorted):
            candidates.append(second_sorted[idx])
        if idx > 0:
            candidates.append(second_sorted[idx - 1])

        if not candidates:
            continue
        best_ts2 = min(candidates, key=lambda t: abs(t - ts1))
        if abs(best_ts2 - ts1) <= max_difference:
            matches.append((ts1, val1, best_ts2, second[best_ts2]))

    return matches


def main():
    parser = argparse.ArgumentParser(
        description="Generate TUM RGB-D associations.txt",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "dataset_dir",
        help="Path to the TUM RGB-D dataset directory",
    )
    parser.add_argument(
        "--rgb",
        default="rgb.txt",
        metavar="FILE",
        help="RGB timestamp file relative to dataset_dir (default: rgb.txt)",
    )
    parser.add_argument(
        "--depth",
        default="depth.txt",
        metavar="FILE",
        help="Depth timestamp file relative to dataset_dir (default: depth.txt)",
    )
    parser.add_argument(
        "--max_diff",
        type=float,
        default=0.02,
        metavar="SECONDS",
        help="Maximum timestamp difference for a valid match (default: 0.02 s)",
    )
    parser.add_argument(
        "-o", "--output",
        default="associations.txt",
        metavar="FILE",
        help="Output file path (default: associations.txt in dataset_dir)",
    )
    parser.add_argument(
        "--relative_paths",
        action="store_true",
        help="Write paths relative to dataset_dir instead of the raw list entries",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir).resolve()
    if not dataset_dir.is_dir():
        print(f"[ERROR] Dataset directory not found: {dataset_dir}", file=sys.stderr)
        sys.exit(1)

    rgb_file   = dataset_dir / args.rgb
    depth_file = dataset_dir / args.depth

    for f in (rgb_file, depth_file):
        if not f.is_file():
            print(f"[ERROR] Timestamp file not found: {f}", file=sys.stderr)
            print("        Did you unpack the TUM dataset fully?", file=sys.stderr)
            sys.exit(1)

    print(f"Reading  RGB list  : {rgb_file}")
    print(f"Reading  depth list: {depth_file}")

    rgb_dict   = read_file_list(str(rgb_file))
    depth_dict = read_file_list(str(depth_file))

    print(f"  RGB   frames : {len(rgb_dict)}")
    print(f"  Depth frames : {len(depth_dict)}")

    matches = associate(rgb_dict, depth_dict, args.max_diff)
    print(f"  Matched pairs: {len(matches)}  (max_diff={args.max_diff:.3f} s)")

    if len(matches) == 0:
        print("[WARN] No matches found. Try increasing --max_diff.", file=sys.stderr)

    # Resolve output path
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = dataset_dir / output_path

    with open(output_path, "w") as out:
        out.write("# TUM RGB-D associations generated by associate_tum.py\n")
        out.write(f"# rgb_file   = {args.rgb}\n")
        out.write(f"# depth_file = {args.depth}\n")
        out.write(f"# max_diff   = {args.max_diff}\n")
        out.write("#\n")
        out.write("# rgb_timestamp rgb_path depth_timestamp depth_path\n")
        for ts1, v1, ts2, v2 in matches:
            out.write(f"{ts1:.6f} {v1} {ts2:.6f} {v2}\n")

    print(f"Written: {output_path}")


if __name__ == "__main__":
    main()
