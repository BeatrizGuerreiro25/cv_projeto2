"""Reading the UA-DETRAC data, drawing, and prediction files (given code, do not change).

Conventions:
  - frames are numbered from 1;
  - boxes are [x1, y1, x2, y2] in pixels;
  - classes: 0 car, 1 bus, 2 van.
"""
import glob
import json
import os

import cv2
import numpy as np

CLASSES = ["car", "bus", "van"]
CLASS_COLORS = [(79, 70, 229), (15, 155, 142), (232, 163, 61)]   # RGB


def xywh_to_xyxy(boxes):
    boxes = np.array(boxes, dtype=np.float64).reshape(-1, 4)
    boxes[:, 2:] += boxes[:, :2]
    return boxes.astype(np.float32)


class Sequence:
    """One video of the dataset and its annotations.

    seq = Sequence("uadetrac_cv/annotations/val/MVI_39271.json")
    gt = seq.gt(1)      # ground truth of frame 1
    """

    def __init__(self, json_path):
        with open(json_path) as f:
            d = json.load(f)
        self.name = d["name"]
        self.split = d["split"]
        self.weather = d["weather"]              # sunny, cloudy, rainy or night
        self.width = d["width"]
        self.height = d["height"]
        self.fps = d["fps"]
        self.num_frames = d["num_frames"]
        self.ignored_regions = np.array(d["ignored_regions"], dtype=np.float32).reshape(-1, 4)   # x, y, w, h
        # Each annotation row: track id, class, x, y, w, h, truncation, occlusion.
        self.frames = {int(t): np.array(rows, dtype=np.float32) for t, rows in d["frames"].items()}
        # "others" vehicles (trucks, ...): not used as ground truth, treated like ignored regions.
        self.dont_care_boxes = {int(t): xywh_to_xyxy(b) for t, b in d["dont_care"].items()}
        # <root>/annotations/<split>/<name>.json
        self.root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(json_path))))
        self.video_path = os.path.join(self.root, "videos", self.split, self.name + ".mp4")

    def __repr__(self):
        return f"Sequence({self.name}, {self.weather}, {self.num_frames} frames)"

    def gt(self, frame):
        """Ground truth of one frame, as a dict of arrays:
        boxes (N x 4), labels, ids (track ids), truncation, occlusion, and
        ignored: True for boxes that the evaluation removes (half or more inside an ignored region)."""
        rows = self.frames.get(frame, np.zeros((0, 8), dtype=np.float32))
        boxes = xywh_to_xyxy(rows[:, 2:6])
        return {
            "boxes": boxes,
            "labels": rows[:, 1].astype(np.int64),
            "ids": rows[:, 0].astype(np.int64),
            "truncation": rows[:, 6],
            "occlusion": rows[:, 7],
            "ignored": ~outside_ignored(self, boxes, frame),
        }

    def dont_care(self, frame):
        """Boxes of the "others" vehicles in one frame."""
        return self.dont_care_boxes.get(frame, np.zeros((0, 4), dtype=np.float32))

    def ignore_mask(self, frame=None):
        """Boolean image, True inside the ignored regions (and the don't-care boxes of `frame`, if given)."""
        mask = np.zeros((self.height, self.width), dtype=bool)
        for x, y, w, h in self.ignored_regions:
            mask[int(y):int(np.ceil(y + h)), int(x):int(np.ceil(x + w))] = True
        if frame is not None:
            for x1, y1, x2, y2 in self.dont_care(frame):
                mask[max(int(y1), 0):int(np.ceil(y2)), max(int(x1), 0):int(np.ceil(x2))] = True
        return mask

    def num_boxes(self):
        return sum(len(rows) for rows in self.frames.values())


def load_split(root, split):
    """The sequences of a split ("train", "val" or "test")."""
    paths = sorted(glob.glob(os.path.join(root, "annotations", split, "*.json")))
    return [Sequence(p) for p in paths]


def eval_frames(seq, stride=10):
    """Frames used for detection evaluation: 1, 11, 21, ..."""
    return list(range(1, seq.num_frames + 1, stride))


def read_frames(video_path, frames=None):
    """Yield (frame number, RGB image) for the frames of a video, starting at frame 1.
    `frames` optionally selects some frame numbers, e.g. eval_frames(seq)."""
    wanted = None if frames is None else set(frames)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(video_path)
    t = 0
    while cap.grab():
        t += 1
        if wanted is not None and t not in wanted:
            continue
        ok, bgr = cap.retrieve()
        if not ok:
            break
        yield t, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    cap.release()


def fraction_inside(boxes, mask):
    """For each box, the fraction of its area that falls inside the mask."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    h, w = mask.shape
    fractions = np.zeros(len(boxes))
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        area = max((x2 - x1) * (y2 - y1), 1e-6)
        c1, c2 = int(np.clip(np.round(x1), 0, w)), int(np.clip(np.round(x2), 0, w))
        r1, r2 = int(np.clip(np.round(y1), 0, h)), int(np.clip(np.round(y2), 0, h))
        fractions[i] = min(mask[r1:r2, c1:c2].sum() / area, 1.0)
    return fractions


def outside_ignored(seq, boxes, frame=None):
    """True for the boxes that are kept: less than half of their area in an ignored region (or a don't-care box).
    This is the rule of the UA-DETRAC toolkit. The evaluation applies it to predictions and ground truth."""
    if len(boxes) == 0:
        return np.zeros(0, dtype=bool)
    return fraction_inside(boxes, seq.ignore_mask(frame)) < 0.5


# Drawing (images are RGB)

def track_color(track_id):
    rng = np.random.default_rng(int(track_id))
    return tuple(int(v) for v in rng.integers(60, 255, 3))


def draw_boxes(img, boxes, labels=None, scores=None, ids=None, color=None, thickness=2):
    """Draw boxes on a copy of the image. Colour: `color` if given, else by track id, else by class."""
    out = img.copy()
    for i, box in enumerate(np.asarray(boxes).reshape(-1, 4)):
        if color is not None:
            c = color
        elif ids is not None:
            c = track_color(ids[i])
        elif labels is not None:
            c = CLASS_COLORS[int(labels[i])]
        else:
            c = (0, 255, 0)
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, thickness)
        text = []
        if ids is not None:
            text.append(f"#{int(ids[i])}")
        if labels is not None:
            text.append(CLASSES[int(labels[i])])
        if scores is not None:
            text.append(f"{float(scores[i]):.2f}")
        if text:
            cv2.putText(out, " ".join(text), (x1, max(10, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1, cv2.LINE_AA)
    return out


def draw_ignored(img, seq, frame=None, alpha=0.5):
    """Darken the ignored regions (and the don't-care boxes of `frame`) on a copy of the image."""
    out = img.copy()
    mask = seq.ignore_mask(frame)
    out[mask] = (out[mask] * (1 - alpha)).astype(np.uint8)
    return out


def draw_frame(seq, frame, img, preds=None, show_gt=False, trails=None):
    """Draw the predictions of one frame (preds as returned by read_predictions), and optionally the ground
    truth (thin white boxes). For tracks, `trails` (a dict, updated here) keeps each track's recent path."""
    vis = draw_ignored(img, seq, frame)
    if show_gt:
        vis = draw_boxes(vis, seq.gt(frame)["boxes"], color=(255, 255, 255), thickness=1)
    p = (preds or {}).get(frame)
    if p is not None and len(p["boxes"]) > 0:
        ids = p.get("ids")
        if ids is not None and np.any(np.asarray(ids) < 0):     # plain detections, not tracks
            ids = None
        vis = draw_boxes(vis, p["boxes"], p.get("labels"), p.get("scores"), ids)
        if ids is not None and trails is not None:
            for box, i in zip(np.asarray(p["boxes"]).reshape(-1, 4), ids):
                path = trails.setdefault(int(i), [])
                path.append((int((box[0] + box[2]) / 2), int(box[3])))      # bottom centre of the box
                points = np.array(path[-25:], dtype=np.int32)                # last second
                cv2.polylines(vis, [points], False, track_color(i), 2, cv2.LINE_AA)
    cv2.putText(vis, f"{seq.name}  frame {frame}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                cv2.LINE_AA)
    return vis


def write_video(seq, out_path, preds=None, show_gt=False, frames=None):
    """Save an .mp4 of a sequence with its predictions (and optionally the ground truth) drawn on it.
    Example: write_video(seq, "out.mp4", read_predictions("tracks/MVI_39271.txt"), frames=range(1, 251))"""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), seq.fps, (seq.width, seq.height))
    trails = {}
    for t, img in read_frames(seq.video_path, frames):
        vis = draw_frame(seq, t, img, preds, show_gt, trails)
        writer.write(cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    writer.release()


# Prediction files: one text file per sequence, one line per box:
#     frame, id, left, top, width, height, score, class
# id is the track id for tracking results and -1 for detections.

def to_numpy(x):
    if hasattr(x, "detach"):          # torch tensor
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def write_predictions(path, preds):
    """preds: dict frame -> {"boxes", "scores", "labels"[, "ids"]} (NumPy arrays or tensors)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        for frame in sorted(preds):
            p = preds[frame]
            boxes = to_numpy(p["boxes"]).astype(np.float64).reshape(-1, 4)
            scores = to_numpy(p["scores"]).reshape(-1)
            labels = to_numpy(p["labels"]).reshape(-1)
            ids = to_numpy(p["ids"]).reshape(-1) if p.get("ids") is not None else -np.ones(len(boxes))
            for (x1, y1, x2, y2), score, label, i in zip(boxes, scores, labels, ids):
                f.write(f"{int(frame)},{int(i)},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},"
                        f"{float(score):.4f},{int(label)}\n")


def read_predictions(path):
    """Read a prediction file: dict frame -> {"boxes", "scores", "labels", "ids"}."""
    if os.path.getsize(path) == 0:
        return {}
    rows = np.loadtxt(path, delimiter=",", ndmin=2)
    preds = {}
    for frame in np.unique(rows[:, 0]).astype(int):
        r = rows[rows[:, 0] == frame]
        preds[int(frame)] = {"boxes": xywh_to_xyxy(r[:, 2:6]), "scores": r[:, 6].astype(np.float32),
                             "labels": r[:, 7].astype(np.int64), "ids": r[:, 1].astype(np.int64)}
    return preds
