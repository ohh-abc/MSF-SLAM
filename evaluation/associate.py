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
The Kinect provides the color and depth images in an un-synchronized way. This
means that the set of time stamps from the color images do not intersect with
those of the depth images. Therefore, we need some way of associating color
images to depth images.

For this purpose, you can use the 'associate.py' script. It reads the time
stamps from the rgb.txt file and the depth.txt file, and joins them by finding
the best matches.
"""

import argparse


def read_file_list(filename):
    """
    Reads a trajectory from a text file.

    File format:
    The file format is "stamp d1 d2 d3 ...", where stamp denotes the time stamp
    (to be matched) and "d1 d2 d3.." is arbitrary data (e.g., a 3D position
    and 3D orientation) associated to this timestamp.

    Input:
        filename -- File name

    Output:
        dict -- dictionary of (stamp, data) tuples
    """
    file = open(filename)
    data = file.read()
    lines = data.replace(",", " ").replace("\t", " ").split("\n")
    # Parse each line: first field = timestamp (float), rest = associated data
    # Skip blank lines and comment lines (starting with #)
    entries = []
    for line in lines:
        line = line.strip()
        if not line or line[0] == "#":
            continue
        fields = [v.strip() for v in line.split() if v.strip()]
        if len(fields) > 1:
            entries.append((float(fields[0]), fields[1:]))
    return dict(entries)


def associate(first_list, second_list, offset, max_difference):
    """
    Associate two dictionaries of (stamp, data). As the time stamps never match
    exactly, we aim to find the closest match for every input tuple.

    Input:
        first_list  -- first dictionary of (stamp, data) tuples
        second_list -- second dictionary of (stamp, data) tuples
        offset      -- time offset between both dictionaries
        max_difference -- search radius for candidate generation

    Output:
        matches -- sorted list of matched tuples ((stamp1, data1), (stamp2, data2))
    """
    first_keys = list(first_list.keys())
    second_keys = list(second_list.keys())
    potential_matches = [
        (abs(a - (b + offset)), a, b)
        for a in first_keys
        for b in second_keys
        if abs(a - (b + offset)) < max_difference
    ]
    potential_matches.sort()
    matches = []
    for diff, a, b in potential_matches:
        if a in first_keys and b in second_keys:
            first_keys.remove(a)
            second_keys.remove(b)
            matches.append((a, b))

    matches.sort()
    return matches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Associates two data files by timestamp."
    )
    parser.add_argument(
        "first_file",
        help="first text file (format: timestamp data)",
    )
    parser.add_argument(
        "second_file",
        help="second text file (format: timestamp data)",
    )
    parser.add_argument(
        "--first_only",
        help="only output associated lines from first file",
        action="store_true",
    )
    parser.add_argument(
        "--offset",
        help="time offset added to the timestamps of the second file (default: 0.0)",
        default=0.0,
    )
    parser.add_argument(
        "--max_difference",
        help="maximally allowed time difference for matching entries (default: 0.02)",
        default=0.02,
    )
    args = parser.parse_args()

    first_list = read_file_list(args.first_file)
    second_list = read_file_list(args.second_file)

    matches = associate(
        first_list, second_list, float(args.offset), float(args.max_difference)
    )

    if args.first_only:
        for a, b in matches:
            print("%f %s" % (a, " ".join(first_list[a])))
    else:
        for a, b in matches:
            print(
                "%f %s %f %s"
                % (a, " ".join(first_list[a]), b - float(args.offset), " ".join(second_list[b]))
            )
