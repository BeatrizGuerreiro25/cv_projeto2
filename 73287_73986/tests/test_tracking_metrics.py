"""Tests of track_metrics.py on small made-up examples (no dataset needed).

    python tests/test_tracking_metrics.py
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from detrac import Sequence  # noqa: E402
from track_metrics import evaluate_sequence, summarize  # noqa: E402

NUM_FRAMES = 10


def car_box(t):
    """Box of a car moving 10 pixels to the right per frame."""
    return [100 + 10 * t, 100, 200 + 10 * t, 180]


def make_sequence():
    """A fake sequence of 10 frames with one car (track id 7), saved as JSON in the format of the dataset."""
    frames = {}
    for t in range(1, NUM_FRAMES + 1):
        x1, y1, x2, y2 = car_box(t)
        frames[str(t)] = [[7, 0, x1, y1, x2 - x1, y2 - y1, 0, 0]]
    d = {"name": "FAKE", "split": "val", "weather": "sunny", "width": 960, "height": 540, "fps": 25,
         "num_frames": NUM_FRAMES, "ignored_regions": [], "frames": frames, "dont_care": {}}
    path = os.path.join(tempfile.mkdtemp(), "annotations", "val", "FAKE.json")
    os.makedirs(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(d, f)
    return Sequence(path)


def track(ids, frames=range(1, NUM_FRAMES + 1)):
    """Predictions that follow the car exactly, with track id ids[t] in frame t."""
    return {t: {"boxes": np.array([car_box(t)], dtype=float), "ids": np.array([ids[t]]), "scores": np.ones(1),
                "labels": np.zeros(1, dtype=int)} for t in frames}


def scores(preds, frames=None):
    return summarize(evaluate_sequence(make_sequence(), preds, frames))


def test_perfect_tracking():
    s = scores(track({t: 1 for t in range(1, 11)}))
    assert abs(s["HOTA"] - 1) < 1e-9 and abs(s["MOTA"] - 1) < 1e-9 and abs(s["IDF1"] - 1) < 1e-9
    assert s["IDSW"] == 0 and s["FP"] == 0 and s["FN"] == 0


def test_identity_switch():
    # Id 1 in frames 1-5, id 2 in frames 6-10: one switch. MOTA = 1 - 1/10; IDF1 = 5 / (5 + 2.5 + 2.5).
    s = scores(track({t: 1 if t <= 5 else 2 for t in range(1, 11)}))
    assert s["IDSW"] == 1
    assert abs(s["MOTA"] - 0.9) < 1e-9
    assert abs(s["IDF1"] - 0.5) < 1e-9
    assert s["HOTA"] < 1


def test_missed_frames():
    # The car is not found in frames 4 and 5: 2 misses out of 10.
    s = scores(track({t: 1 for t in range(1, 11)}, frames=[1, 2, 3, 6, 7, 8, 9, 10]))
    assert s["FN"] == 2
    assert abs(s["MOTA"] - 0.8) < 1e-9


def test_false_positives():
    preds = track({t: 1 for t in range(1, 11)})
    for t, p in preds.items():       # add a box far from the car in every frame
        p["boxes"] = np.vstack([p["boxes"], [[600, 400, 700, 480]]])
        p["ids"] = np.array([1, 2])
    s = scores(preds)
    assert s["FP"] == 10
    assert abs(s["MOTA"] - 0.0) < 1e-9


def test_evaluate_only_processed_frames():
    # Tracking every 2nd frame: evaluated on all frames, half the boxes are missed; on frames 1, 3, ... none.
    preds = track({t: 1 for t in range(1, 11)}, frames=range(1, 11, 2))
    assert scores(preds)["FN"] == 5
    assert abs(scores(preds, frames=range(1, 11, 2))["HOTA"] - 1) < 1e-9


def test_detections_without_ids_are_rejected():
    preds = track({t: -1 for t in range(1, 11)})     # -1 is the id of plain detections
    try:
        scores(preds)
    except ValueError:
        return
    raise AssertionError("expected a ValueError")


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok", test.__name__)
    print(f"all {len(tests)} tests passed")
