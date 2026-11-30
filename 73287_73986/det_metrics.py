"""Detection metrics: COCO mAP with torchmetrics, as in Lab 10 (given code, do not change).

    ev = DetectionEvaluator()
    for each sequence and each frame t in eval_frames(seq):
        ev.add(seq, t, boxes, scores, labels)
    print_det_table([("my detector", ev.compute())])
"""
import numpy as np
import torch
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou

from detrac import CLASSES, outside_ignored, to_numpy


class DetectionEvaluator:
    """Accumulates the predictions of many frames, then computes mAP.

    Boxes with half or more of their area in an ignored region (or on a don't-care vehicle) are removed first,
    both predictions and ground truth. With class_agnostic=True all labels become 0: this measures whether the
    vehicles are found, whatever their class.
    """

    def __init__(self, class_agnostic=False):
        self.class_agnostic = class_agnostic
        self.metric = MeanAveragePrecision(box_format="xyxy", class_metrics=True)
        self.metric50 = MeanAveragePrecision(box_format="xyxy", class_metrics=True, iou_thresholds=[0.5])
        self.num_frames = 0
        self.num_removed = 0       # predictions removed (ignored regions, don't-care vehicles)

    def add(self, seq, frame, boxes, scores, labels):
        boxes = to_numpy(boxes).astype(np.float32).reshape(-1, 4)
        scores = to_numpy(scores).astype(np.float32).reshape(-1)
        labels = to_numpy(labels).astype(np.int64).reshape(-1)
        keep = outside_ignored(seq, boxes, frame)
        self.num_removed += int(np.sum(~keep))

        gt = seq.gt(frame)
        gt_boxes = gt["boxes"][~gt["ignored"]]
        gt_labels = gt["labels"][~gt["ignored"]]
        pred_labels = labels[keep]
        if self.class_agnostic:
            pred_labels = np.zeros_like(pred_labels)
            gt_labels = np.zeros_like(gt_labels)

        pred = [{"boxes": torch.tensor(boxes[keep]), "scores": torch.tensor(scores[keep]),
                 "labels": torch.tensor(pred_labels)}]
        target = [{"boxes": torch.tensor(gt_boxes), "labels": torch.tensor(gt_labels)}]
        self.metric.update(pred, target)
        self.metric50.update(pred, target)
        self.num_frames += 1

    def compute(self):
        """A dict with map, map_50, map_75, map_small/medium/large, mar_100, and per class AP_<class>, AP50_<class>.
        Values are in [0, 1]; NaN when there is no ground truth."""
        r = self.metric.compute()
        r50 = self.metric50.compute()
        out = {}
        for k in ["map", "map_50", "map_75", "map_small", "map_medium", "map_large", "mar_100"]:
            out[k] = float(r[k])
        names = ["all"] if self.class_agnostic else CLASSES
        for prefix, res in [("AP", r), ("AP50", r50)]:
            per_class = dict(zip(to_numpy(res["classes"]).reshape(-1).tolist(),
                                 to_numpy(res["map_per_class"]).reshape(-1).tolist()))
            for c, name in enumerate(names):
                out[f"{prefix}_{name}"] = per_class.get(c, -1)
        out = {k: (float("nan") if v < 0 else float(v)) for k, v in out.items()}    # torchmetrics uses -1
        out["num_frames"] = self.num_frames
        out["removed_in_ignored"] = self.num_removed
        return out


def match_detections(pred_boxes, pred_scores, gt_boxes, iou_threshold=0.5):
    """Greedy matching of one frame's predictions to its ground truth, ignoring classes (as in Lab 9).
    Predictions are taken by decreasing score; each one takes the free ground-truth box with the highest IoU,
    if that IoU is at least iou_threshold.

    Returns pred_matched (P,) bool, gt_matched (G,) bool, and gt_iou (G,): IoU with the matching prediction.
    """
    pred_boxes = torch.tensor(to_numpy(pred_boxes), dtype=torch.float32).reshape(-1, 4)
    gt_boxes = torch.tensor(to_numpy(gt_boxes), dtype=torch.float32).reshape(-1, 4)
    pred_matched = np.zeros(len(pred_boxes), dtype=bool)
    gt_matched = np.zeros(len(gt_boxes), dtype=bool)
    gt_iou = np.zeros(len(gt_boxes), dtype=np.float32)
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return pred_matched, gt_matched, gt_iou

    ious = box_iou(pred_boxes, gt_boxes).numpy()
    order = np.argsort(-to_numpy(pred_scores).reshape(-1), kind="stable")
    for p in order:
        candidates = np.where(gt_matched, -1.0, ious[p])
        g = int(candidates.argmax())
        if candidates[g] >= iou_threshold:
            pred_matched[p] = True
            gt_matched[g] = True
            gt_iou[g] = candidates[g]
    return pred_matched, gt_matched, gt_iou


def print_det_table(rows, per_class=True):
    """Print one line per (name, result of compute()), in %."""
    columns = ["map_50", "map", "map_small", "map_medium", "map_large"]
    header = ["mAP50", "mAP", "mAP-S", "mAP-M", "mAP-L"]
    if per_class:
        columns += [f"AP50_{c}" for c in CLASSES]
        header += [f"{c}50" for c in CLASSES]
    width = max(12, max(len(name) for name, _ in rows))
    print(" " * width + "".join(f"{h:>9}" for h in header))
    for name, r in rows:
        print(f"{name:<{width}}" + "".join(f"{r.get(c, float('nan')) * 100:9.1f}" for c in columns))
