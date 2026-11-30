"""Checks the format of your result files before you submit them.

    python tests/check_results.py --split test --dets ../output/detections/test --tracks ../output/tracks/test
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from detrac import CLASSES, eval_frames, load_split  # noqa: E402


def check_file(path, seq, tracks):
    """A list of the problems found in one result file."""
    if not os.path.exists(path):
        return ["file not found"]
    if os.path.getsize(path) == 0:
        return ["empty file"]
    try:
        rows = np.loadtxt(path, delimiter=",", ndmin=2)
    except ValueError as e:
        return [f"cannot be read: {e}"]
    if rows.shape[1] != 8:
        return [f"{rows.shape[1]} columns instead of 8 (frame, id, left, top, width, height, score, class)"]

    problems = []
    frames, ids = rows[:, 0].astype(int), rows[:, 1].astype(int)
    if frames.min() < 1 or frames.max() > seq.num_frames:
        problems.append(f"frames must be between 1 and {seq.num_frames} (found {frames.min()} to {frames.max()})")
    if np.any(rows[:, 4] < 0) or np.any(rows[:, 5] < 0):
        problems.append("some boxes have a negative width or height (columns are left, top, width, height)")
    if np.any(rows[:, 6] < 0) or np.any(rows[:, 6] > 1):
        problems.append("scores must be between 0 and 1")
    if not np.all(np.isin(rows[:, 7], range(len(CLASSES)))):
        problems.append(f"classes must be 0 to {len(CLASSES) - 1} ({', '.join(CLASSES)})")
    if tracks:
        if np.any(ids < 0):
            problems.append("track ids must be >= 0")
        pairs = set()
        for frame, i in zip(frames, ids):
            if (frame, i) in pairs:
                problems.append(f"frame {frame}: track id {i} appears twice")
                break
            pairs.add((frame, i))
        if len(np.unique(frames)) < 0.5 * seq.num_frames:
            problems.append(f"only {len(np.unique(frames))} of {seq.num_frames} frames have tracks: "
                            f"did you track every frame?")
    else:
        missing = set(eval_frames(seq)) - set(frames)
        if len(missing) > 0.5 * len(eval_frames(seq)):
            problems.append(f"{len(missing)} of the {len(eval_frames(seq))} evaluation frames (1, 11, 21, ...) "
                            f"have no detections")
    return problems


def check_folder(seqs, folder, tracks):
    ok = True
    for seq in seqs:
        problems = check_file(os.path.join(folder, seq.name + ".txt"), seq, tracks)
        for p in problems:
            print(f"  {seq.name}: {p}")
        ok = ok and not problems
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.join("..", "uadetrac_cv"))
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--dets", help="folder with detection files")
    parser.add_argument("--tracks", help="folder with tracking files")
    args = parser.parse_args()
    seqs = load_split(args.data, args.split)
    for folder, tracks in [(args.dets, False), (args.tracks, True)]:
        if folder:
            print(f"{'Tracks' if tracks else 'Detections'} in {folder}:")
            print("  ok" if check_folder(seqs, folder, tracks) else "  problems found (see above)")
