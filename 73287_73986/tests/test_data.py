"""Checks that the dataset is complete and readable, and that the ground truth gets perfect scores.

    python tests/test_data.py --data ../uadetrac_cv
"""
import argparse
import glob
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from det_metrics import DetectionEvaluator  # noqa: E402
from detrac import eval_frames, load_split, read_frames, read_predictions, write_predictions  # noqa: E402
from track_metrics import evaluate_sequence, summarize  # noqa: E402


def check_splits(data):
    sizes = {split: len(load_split(data, split)) for split in ["train", "val", "test"]}
    assert sizes == {"train": 60, "val": 4, "test": 8}, sizes
    print("ok splits:", sizes)


def check_training_images(data):
    for split in ["train", "val"]:
        images = glob.glob(os.path.join(data, "images", split, "*.jpg"))
        labels = glob.glob(os.path.join(data, "labels", split, "*.txt"))
        assert len(images) > 0 and len(images) == len(labels), (split, len(images), len(labels))
        print(f"ok {split} images: {len(images)} images with labels")


def check_videos(data):
    for split in ["val", "test"]:
        for seq in load_split(data, split):
            cap = cv2.VideoCapture(seq.video_path)
            assert cap.isOpened(), seq.video_path
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == seq.num_frames, seq.name
            cap.release()
    seq = load_split(data, "val")[0]
    t, frame = next(read_frames(seq.video_path, frames=[seq.num_frames]))
    assert t == seq.num_frames and frame.shape == (seq.height, seq.width, 3)
    print("ok videos: 12 videos with the right number of frames")


def check_ground_truth_scores(data):
    """The ground truth, used as predictions, must get perfect scores."""
    seq = load_split(data, "val")[0]
    ev = DetectionEvaluator()
    tracks = {}
    for t in range(1, seq.num_frames + 1):
        gt = seq.gt(t)
        p = {"boxes": gt["boxes"], "scores": np.ones(len(gt["boxes"])), "labels": gt["labels"], "ids": gt["ids"]}
        tracks[t] = p
        if t in eval_frames(seq):
            ev.add(seq, t, p["boxes"], p["scores"], p["labels"])
    det = ev.compute()
    assert abs(det["map_50"] - 1) < 1e-6 and abs(det["map"] - 1) < 1e-6, det
    trk = summarize(evaluate_sequence(seq, tracks))
    assert abs(trk["HOTA"] - 1) < 1e-9 and abs(trk["MOTA"] - 1) < 1e-9 and abs(trk["IDF1"] - 1) < 1e-9, trk
    print(f"ok ground truth of {seq.name}: mAP 1.0, HOTA 1.0, MOTA 1.0, IDF1 1.0")

    # Writing and reading the predictions back gives the same scores.
    path = os.path.join(tempfile.mkdtemp(), seq.name + ".txt")
    write_predictions(path, tracks)
    trk2 = summarize(evaluate_sequence(seq, read_predictions(path)))
    assert abs(trk2["HOTA"] - 1) < 1e-9, trk2
    print("ok write_predictions / read_predictions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.join("..", "uadetrac_cv"))
    args = parser.parse_args()
    check_splits(args.data)
    check_training_images(args.data)
    check_videos(args.data)
    check_ground_truth_scores(args.data)
    print("all checks passed")
