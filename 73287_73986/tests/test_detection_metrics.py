"""Tests of det_metrics.py on small made-up examples (no dataset needed).

    python tests/test_detection_metrics.py
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from det_metrics import DetectionEvaluator, match_detections  # noqa: E402
from detrac import Sequence  # noqa: E402

# Four vehicles in frame 1: (track id, class, x1, y1, x2, y2). Classes: 0 car, 1 bus, 2 van.
VEHICLES = [(1, 0, 100, 100, 200, 180), (2, 0, 300, 100, 400, 180), (3, 1, 500, 100, 700, 250),
            (4, 2, 100, 300, 220, 400)]
IGNORED_REGION = [800, 0, 160, 100]          # x, y, w, h
DONT_CARE = [600, 350, 750, 450]             # an "others" vehicle, x1, y1, x2, y2


def make_sequence():
    """A fake one-frame sequence saved as JSON, in the format of the dataset."""
    d = {"name": "FAKE", "split": "val", "weather": "sunny", "width": 960, "height": 540, "fps": 25,
         "num_frames": 1, "ignored_regions": [IGNORED_REGION],
         "frames": {"1": [[i, c, x1, y1, x2 - x1, y2 - y1, 0, 0] for i, c, x1, y1, x2, y2 in VEHICLES]},
         "dont_care": {"1": [[DONT_CARE[0], DONT_CARE[1], DONT_CARE[2] - DONT_CARE[0], DONT_CARE[3] - DONT_CARE[1]]]}}
    path = os.path.join(tempfile.mkdtemp(), "annotations", "val", "FAKE.json")
    os.makedirs(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(d, f)
    return Sequence(path)


def evaluate(boxes, scores, labels, class_agnostic=False):
    ev = DetectionEvaluator(class_agnostic)
    ev.add(make_sequence(), 1, np.array(boxes, dtype=float).reshape(-1, 4), np.array(scores), np.array(labels))
    return ev.compute()


def gt_boxes():
    return [v[2:] for v in VEHICLES], [v[1] for v in VEHICLES]


def test_perfect_detections():
    boxes, labels = gt_boxes()
    r = evaluate(boxes, [0.9] * 4, labels)
    assert abs(r["map_50"] - 1) < 1e-6 and abs(r["map"] - 1) < 1e-6


def test_no_detections():
    r = evaluate([], [], [])
    assert r["map_50"] == 0


def test_half_of_the_vehicles():
    # Only the two cars are found: car AP50 = 1, bus and van AP50 = 0, so mAP50 = 1/3.
    boxes, labels = gt_boxes()
    r = evaluate(boxes[:2], [0.9, 0.8], labels[:2])
    assert abs(r["AP50_car"] - 1) < 1e-6
    assert r["AP50_bus"] == 0 and r["AP50_van"] == 0
    assert abs(r["map_50"] - 1 / 3) < 1e-6


def test_wrong_class():
    # The van is predicted as a car: per class it is an error, class-agnostic it is correct.
    boxes, labels = gt_boxes()
    labels[3] = 0
    assert evaluate(boxes, [0.9] * 4, labels)["AP50_van"] == 0
    assert abs(evaluate(boxes, [0.9] * 4, labels, class_agnostic=True)["map_50"] - 1) < 1e-6


def test_false_positive_lowers_precision():
    boxes, labels = gt_boxes()
    r = evaluate(boxes + [[300, 300, 400, 380]], [0.5] * 4 + [0.95], labels + [0])   # best score is wrong
    assert r["AP50_car"] < 1


def test_predictions_in_ignored_regions_are_removed():
    boxes, labels = gt_boxes()
    x, y, w, h = IGNORED_REGION
    r = evaluate(boxes + [[x + 10, y + 10, x + w - 10, y + h - 10]], [0.9] * 5, labels + [0])
    assert abs(r["map_50"] - 1) < 1e-6
    assert r["removed_in_ignored"] == 1


def test_predictions_on_dont_care_vehicles_are_removed():
    boxes, labels = gt_boxes()
    r = evaluate(boxes + [DONT_CARE], [0.9] * 5, labels + [2])
    assert abs(r["map_50"] - 1) < 1e-6
    assert r["removed_in_ignored"] == 1


def test_match_detections():
    gt = [[0, 0, 100, 100], [200, 0, 300, 100]]
    preds = [[0, 0, 100, 90], [500, 500, 600, 600]]          # one good box (IoU 0.9), one false positive
    pred_matched, gt_matched, gt_iou = match_detections(preds, [0.9, 0.8], gt, iou_threshold=0.5)
    assert list(pred_matched) == [True, False]
    assert list(gt_matched) == [True, False]
    assert abs(gt_iou[0] - 0.9) < 1e-6


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok", test.__name__)
    print(f"all {len(tests)} tests passed")
