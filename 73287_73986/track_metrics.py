"""Tracking metrics: HOTA, CLEAR MOT (MOTA) and Identity (IDF1) (given code, do not change).

A short re-implementation of TrackEval (github.com/JonathonLuiten/TrackEval), the code of the MOTChallenge
benchmark; it gives the same numbers.

    results = [evaluate_sequence(seq, read_predictions(path_of(seq))) for seq in seqs]
    print_track_table([("TOTAL", summarize(combine(results)))])
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from detrac import outside_ignored

EPS = np.finfo("float").eps
ALPHAS = np.arange(0.05, 0.99, 0.05)     # IoU thresholds of HOTA: 0.05, 0.10, ..., 0.95
IOU_THRESHOLD = 0.5                      # IoU threshold of CLEAR MOT and IDF1


def iou_matrix(a, b):
    """IoU between every box of a and every box of b ([x1, y1, x2, y2])."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, EPS), 0.0)


def prepare(seq, preds, frames=None):
    """Per frame: the ground-truth ids, the predicted ids and their IoU matrix.

    Boxes in ignored regions or on don't-care vehicles are removed first (predictions and ground truth).
    Ids are renumbered 0, 1, 2, ... so that they can index arrays. `frames`: the frames to evaluate (default: all).
    """
    if frames is None:
        frames = range(1, seq.num_frames + 1)
    gt_index, pred_index = {}, {}       # original id -> 0, 1, 2, ...
    data = {"gt_ids": [], "tracker_ids": [], "similarity_scores": [], "removed_in_ignored": 0}
    for t in sorted(frames):
        gt = seq.gt(t)
        gt_boxes = gt["boxes"][~gt["ignored"]]
        gt_ids = gt["ids"][~gt["ignored"]]

        p = preds.get(t)
        if p is None or len(p["boxes"]) == 0:
            pred_boxes, pred_ids = np.zeros((0, 4)), np.zeros(0, dtype=int)
        else:
            keep = outside_ignored(seq, p["boxes"], t)
            data["removed_in_ignored"] += int(np.sum(~keep))
            pred_boxes = np.asarray(p["boxes"])[keep]
            pred_ids = np.asarray(p["ids"])[keep]
        if np.any(pred_ids < 0):
            raise ValueError(f"{seq.name}, frame {t}: track ids must be >= 0 (are these plain detections?)")
        if len(np.unique(pred_ids)) != len(pred_ids):
            raise ValueError(f"{seq.name}, frame {t}: the same track id appears twice")

        data["gt_ids"].append(np.array([gt_index.setdefault(int(i), len(gt_index)) for i in gt_ids], dtype=int))
        data["tracker_ids"].append(np.array([pred_index.setdefault(int(i), len(pred_index)) for i in pred_ids],
                                            dtype=int))
        data["similarity_scores"].append(iou_matrix(gt_boxes, pred_boxes))

    data["num_timesteps"] = len(data["gt_ids"])
    data["num_gt_ids"] = len(gt_index)
    data["num_tracker_ids"] = len(pred_index)
    data["num_gt_dets"] = sum(len(ids) for ids in data["gt_ids"])
    data["num_tracker_dets"] = sum(len(ids) for ids in data["tracker_ids"])
    return data


def clear_counts(data):
    """CLEAR MOT: true positives, misses, false positives, identity switches, ..."""
    num_gt = data["num_gt_ids"]
    r = {"CLR_TP": 0, "CLR_FN": 0, "CLR_FP": 0, "IDSW": 0, "MOTP_sum": 0.0}
    frames_present = np.zeros(num_gt)      # per gt vehicle: frames where it is in the ground truth
    frames_tracked = np.zeros(num_gt)      # per gt vehicle: frames where it is matched
    times_tracked_again = np.zeros(num_gt)
    last_match = np.full(num_gt, np.nan)   # last predicted id matched to each gt vehicle
    prev_match = np.full(num_gt, np.nan)   # predicted id matched in the previous frame (nan if none)

    for gt_ids, pred_ids, iou in zip(data["gt_ids"], data["tracker_ids"], data["similarity_scores"]):
        if len(gt_ids) == 0:
            r["CLR_FP"] += len(pred_ids)
            continue
        if len(pred_ids) == 0:
            r["CLR_FN"] += len(gt_ids)
            frames_present[gt_ids] += 1
            continue
        # Matching with the Hungarian algorithm; keeping the match of the previous frame has priority.
        score = 1000.0 * (pred_ids[None, :] == prev_match[gt_ids][:, None]) + iou
        score[iou < IOU_THRESHOLD - EPS] = 0
        rows, cols = linear_sum_assignment(-score)
        ok = score[rows, cols] > EPS
        rows, cols = rows[ok], cols[ok]
        matched_gt, matched_pred = gt_ids[rows], pred_ids[cols]

        before = last_match[matched_gt]
        r["IDSW"] += int(np.sum(~np.isnan(before) & (matched_pred != before)))
        frames_present[gt_ids] += 1
        frames_tracked[matched_gt] += 1
        was_untracked = np.isnan(prev_match)
        last_match[matched_gt] = matched_pred
        prev_match[:] = np.nan
        prev_match[matched_gt] = matched_pred
        times_tracked_again += was_untracked & ~np.isnan(prev_match)

        r["CLR_TP"] += len(rows)
        r["CLR_FN"] += len(gt_ids) - len(rows)
        r["CLR_FP"] += len(pred_ids) - len(rows)
        r["MOTP_sum"] += float(iou[rows, cols].sum())

    tracked_ratio = frames_tracked[frames_present > 0] / frames_present[frames_present > 0]
    r["MT"] = int(np.sum(tracked_ratio > 0.8))            # mostly tracked
    r["PT"] = int(np.sum(tracked_ratio >= 0.2)) - r["MT"]  # partly tracked
    r["ML"] = num_gt - r["MT"] - r["PT"]                    # mostly lost
    r["Frag"] = int(np.sum(times_tracked_again[times_tracked_again > 0] - 1))
    return r


def identity_counts(data):
    """Identity metrics: each gt trajectory is matched to at most one predicted trajectory for the whole video."""
    num_gt, num_pred = data["num_gt_ids"], data["num_tracker_ids"]
    if data["num_gt_dets"] == 0 or data["num_tracker_dets"] == 0:
        return {"IDTP": 0, "IDFN": data["num_gt_dets"], "IDFP": data["num_tracker_dets"]}

    overlap = np.zeros((num_gt, num_pred))     # frames where gt g and prediction p match (IoU >= 0.5)
    gt_len, pred_len = np.zeros(num_gt), np.zeros(num_pred)
    for gt_ids, pred_ids, iou in zip(data["gt_ids"], data["tracker_ids"], data["similarity_scores"]):
        rows, cols = np.nonzero(iou >= IOU_THRESHOLD - EPS)
        overlap[gt_ids[rows], pred_ids[cols]] += 1
        gt_len[gt_ids] += 1
        pred_len[pred_ids] += 1

    # Cost of each pairing, with an extra "unmatched" option for every trajectory.
    n = num_gt + num_pred
    fn_cost, fp_cost = np.zeros((n, n)), np.zeros((n, n))
    fn_cost[:num_gt, num_pred:] = 1e10
    fp_cost[num_gt:, :num_pred] = 1e10
    for g in range(num_gt):
        fn_cost[g, :num_pred] = gt_len[g]
        fn_cost[g, num_pred + g] = gt_len[g]
    for p in range(num_pred):
        fp_cost[:num_gt, p] = pred_len[p]
        fp_cost[p + num_gt, p] = pred_len[p]
    fn_cost[:num_gt, :num_pred] -= overlap
    fp_cost[:num_gt, :num_pred] -= overlap

    rows, cols = linear_sum_assignment(fn_cost + fp_cost)
    idfn = int(fn_cost[rows, cols].sum())
    idfp = int(fp_cost[rows, cols].sum())
    return {"IDTP": int(gt_len.sum()) - idfn, "IDFN": idfn, "IDFP": idfp}


def hota_counts(data):
    """HOTA counts for every IoU threshold alpha in ALPHAS."""
    num_gt, num_pred = data["num_gt_ids"], data["num_tracker_ids"]
    r = {k: np.zeros(len(ALPHAS)) for k in ["HOTA_TP", "HOTA_FN", "HOTA_FP", "AssA", "AssRe", "AssPr", "LocA"]}
    if data["num_gt_dets"] == 0 or data["num_tracker_dets"] == 0:
        r["HOTA_FN"][:] = data["num_gt_dets"]
        r["HOTA_FP"][:] = data["num_tracker_dets"]
        r["LocA"][:] = 1.0
        return r

    # 1. How well each gt trajectory and each predicted trajectory align over the whole video.
    overlap = np.zeros((num_gt, num_pred))
    gt_len, pred_len = np.zeros((num_gt, 1)), np.zeros((1, num_pred))
    for gt_ids, pred_ids, iou in zip(data["gt_ids"], data["tracker_ids"], data["similarity_scores"]):
        denom = iou.sum(0)[None, :] + iou.sum(1)[:, None] - iou
        normalised = np.zeros_like(iou)
        normalised[denom > EPS] = iou[denom > EPS] / denom[denom > EPS]
        overlap[gt_ids[:, None], pred_ids[None, :]] += normalised
        gt_len[gt_ids] += 1
        pred_len[0, pred_ids] += 1
    alignment = overlap / (gt_len + pred_len - overlap)

    # 2. Match each frame (Hungarian on alignment x IoU), then count for each alpha.
    matches = np.zeros((len(ALPHAS), num_gt, num_pred))
    for gt_ids, pred_ids, iou in zip(data["gt_ids"], data["tracker_ids"], data["similarity_scores"]):
        if len(gt_ids) == 0:
            r["HOTA_FP"] += len(pred_ids)
            continue
        if len(pred_ids) == 0:
            r["HOTA_FN"] += len(gt_ids)
            continue
        score = alignment[gt_ids[:, None], pred_ids[None, :]] * iou
        rows, cols = linear_sum_assignment(-score)
        for a, alpha in enumerate(ALPHAS):
            ok = iou[rows, cols] >= alpha - EPS
            tp = int(ok.sum())
            r["HOTA_TP"][a] += tp
            r["HOTA_FN"][a] += len(gt_ids) - tp
            r["HOTA_FP"][a] += len(pred_ids) - tp
            if tp > 0:
                r["LocA"][a] += iou[rows[ok], cols[ok]].sum()
                matches[a, gt_ids[rows[ok]], pred_ids[cols[ok]]] += 1

    # 3. Association scores.
    for a in range(len(ALPHAS)):
        m = matches[a]
        tp = max(1, r["HOTA_TP"][a])
        r["AssA"][a] = np.sum(m * m / np.maximum(1, gt_len + pred_len - m)) / tp
        r["AssRe"][a] = np.sum(m * m / np.maximum(1, gt_len)) / tp
        r["AssPr"][a] = np.sum(m * m / np.maximum(1, pred_len)) / tp
    r["LocA"] = np.maximum(1e-10, r["LocA"]) / np.maximum(1e-10, r["HOTA_TP"])
    return r


def evaluate_sequence(seq, preds, frames=None):
    """All the counts for one sequence. Use summarize() to get the scores.
    preds: dict frame -> {"boxes", "ids", ...}, as returned by detrac.read_predictions.
    frames: evaluate only these frames, e.g. range(1, seq.num_frames + 1, 2) if you tracked every 2nd frame."""
    data = prepare(seq, preds, frames)
    result = {"name": seq.name, "weather": seq.weather, "num_gt_ids": data["num_gt_ids"],
              "num_tracker_ids": data["num_tracker_ids"], "num_gt_dets": data["num_gt_dets"],
              "removed_in_ignored": data["removed_in_ignored"]}
    result.update(clear_counts(data))
    result.update(identity_counts(data))
    result.update(hota_counts(data))
    return result


def summarize(c):
    """The scores (in [0, 1], or counts) of one evaluate_sequence() result, or of combine()."""
    det_a = c["HOTA_TP"] / np.maximum(1, c["HOTA_TP"] + c["HOTA_FN"] + c["HOTA_FP"])
    hota = np.sqrt(det_a * c["AssA"])
    num_gt = c["CLR_TP"] + c["CLR_FN"]
    return {
        "HOTA": float(hota.mean()),
        "DetA": float(det_a.mean()),
        "AssA": float(c["AssA"].mean()),
        "LocA": float(c["LocA"].mean()),
        "MOTA": (c["CLR_TP"] - c["CLR_FP"] - c["IDSW"]) / max(1, num_gt),
        "MOTP": c["MOTP_sum"] / max(1, c["CLR_TP"]),
        "IDF1": c["IDTP"] / max(1, c["IDTP"] + 0.5 * c["IDFP"] + 0.5 * c["IDFN"]),
        "IDP": c["IDTP"] / max(1, c["IDTP"] + c["IDFP"]),
        "IDR": c["IDTP"] / max(1, c["IDTP"] + c["IDFN"]),
        "Recall": c["CLR_TP"] / max(1, num_gt),
        "Precision": c["CLR_TP"] / max(1, c["CLR_TP"] + c["CLR_FP"]),
        "FP": int(c["CLR_FP"]),
        "FN": int(c["CLR_FN"]),
        "IDSW": int(c["IDSW"]),
        "Frag": int(c["Frag"]),
        "MT": int(c["MT"]),
        "ML": int(c["ML"]),
        "GT_IDs": int(c["num_gt_ids"]),
        "IDs": int(c["num_tracker_ids"]),
    }


def combine(results):
    """Combine several sequences as TrackEval does: counts are summed (scores are not averaged); the association
    and localisation scores are averaged, weighted by each sequence's HOTA true positives."""
    out = {}
    for k in ["CLR_TP", "CLR_FN", "CLR_FP", "IDSW", "MOTP_sum", "MT", "PT", "ML", "Frag", "IDTP", "IDFN", "IDFP",
              "num_gt_ids", "num_tracker_ids", "num_gt_dets", "removed_in_ignored"]:
        out[k] = sum(r[k] for r in results)
    for k in ["HOTA_TP", "HOTA_FN", "HOTA_FP"]:
        out[k] = np.sum([r[k] for r in results], axis=0)
    weight = np.maximum(1e-10, out["HOTA_TP"])
    for k in ["AssA", "AssRe", "AssPr", "LocA"]:
        out[k] = np.sum([r[k] * r["HOTA_TP"] for r in results], axis=0) / weight
    return out


def print_track_table(rows):
    """Print one line per (name, summarize(...) result)."""
    scores = ["HOTA", "DetA", "AssA", "MOTA", "IDF1"]
    counts = ["IDSW", "Frag", "FP", "FN", "IDs", "GT_IDs"]
    width = max(12, max(len(name) for name, _ in rows))
    print(" " * width + "".join(f"{h:>8}" for h in scores + counts))
    for name, s in rows:
        print(f"{name:<{width}}" + "".join(f"{s[k] * 100:8.1f}" for k in scores)
              + "".join(f"{s[k]:8d}" for k in counts))
