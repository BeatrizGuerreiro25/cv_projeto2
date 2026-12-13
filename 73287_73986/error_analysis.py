from collections import defaultdict
import cv2
import matplotlib.pyplot as plt
import numpy as np
from detrac import outside_ignored, to_numpy
from det_metrics import match_detections


# Adaptado do lab10
def draw_gt_and_preds(img_rgb, gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores,
                      class_names, gt_color=(0, 220, 0), pred_color=(220, 40, 40)):

    # Ground Truth (verde)
    for box, lbl in zip(gt_boxes, gt_labels):
        x1, y1, x2, y2 = [int(v) for v in box]
        cname = class_names[int(lbl)]
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), gt_color, 2)
        label_txt = f"GT: {cname}"
        cv2.putText(img_rgb, label_txt, (x1, max(14, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, gt_color, 2)

    # Deteções (vermelho)
    for box, lbl, score in zip(pred_boxes, pred_labels, pred_scores):
        x1, y1, x2, y2 = [int(v) for v in box]
        cname = class_names[int(lbl)]
        label_txt = f"Pred: {cname} {float(score):.2f}"
        y_txt = y2 + 14 if y1 < 20 else max(14, y1 - 18)
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), pred_color, 2)
        cv2.putText(img_rgb, label_txt, (x1, y_txt),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, pred_color, 2)

    return img_rgb


def box_iou_matrix(boxes_a, boxes_b):
    """boxes_a: (M, 4), boxes_b: (N, 4) em [x1, y1, x2, y2] -> matriz (M, N)."""
    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def analyze_frame(gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores, iou_thresh=0.5):
    """Classifica deteções e GTs de um frame em TP, FP, FN e Confusões de classe."""
    p_boxes = np.asarray(pred_boxes, dtype=np.float32)
    p_labels = np.asarray(pred_labels, dtype=np.int64)
    p_scores = np.asarray(pred_scores, dtype=np.float32)

    g_boxes = np.asarray(gt_boxes, dtype=np.float32)
    g_labels = np.asarray(gt_labels, dtype=np.int64)

    if len(p_boxes) > 0:
        order = np.argsort(-p_scores)
        p_boxes, p_labels, p_scores = p_boxes[order], p_labels[order], p_scores[order]

    ious = box_iou_matrix(p_boxes, g_boxes)
    matched_gt = set()
    tps, fps, confusions = [], [], []

    for i in range(len(p_boxes)):
        if len(g_boxes) == 0:
            fps.append({"pred_box": p_boxes[i], "pred_label": int(p_labels[i]), "pred_score": float(p_scores[i])})
            continue

        best_j = int(np.argmax(ious[i]))
        best_iou = float(ious[i, best_j])

        if best_iou >= iou_thresh and best_j not in matched_gt:
            matched_gt.add(best_j)
            if int(p_labels[i]) == int(g_labels[best_j]):
                tps.append({"pred_idx": i, "gt_idx": best_j, "iou": best_iou})
            else:
                confusions.append({
                    "pred_box": p_boxes[i],
                    "pred_label": int(p_labels[i]),
                    "pred_score": float(p_scores[i]),
                    "gt_box": g_boxes[best_j],
                    "gt_label": int(g_labels[best_j]),
                    "iou": best_iou,
                })
        else:
            fps.append({"pred_box": p_boxes[i], "pred_label": int(p_labels[i]), "pred_score": float(p_scores[i])})

    fns = []
    for j in range(len(g_boxes)):
        if j not in matched_gt:
            box = g_boxes[j]
            area = float(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]))
            fns.append({"gt_box": box, "gt_label": int(g_labels[j]), "area": area})

    return {
        "tps": tps,
        "fps": fps,
        "fns": fns,
        "confusions": confusions,
        "error_score": len(fps) + len(fns) + len(confusions),
    }


def collect_error_records(model, seqs, detect_sequence_fn, read_frames_fn, eval_frames_fn,
                          class_map=None, conf=0.25, imgsz=640, iou_thresh=0.5):
    records = []

    for seq in seqs:
        preds_by_t = detect_sequence_fn(model, seq, class_map=class_map, conf=conf, imgsz=imgsz)
        weather = getattr(seq, "weather", "unknown")

        for t, _ in read_frames_fn(seq.video_path, eval_frames_fn(seq)):
            p = preds_by_t.get(t, {"boxes": [], "scores": [], "labels": []})
            '''pred_boxes = np.asarray(p["boxes"])
            pred_scores = np.asarray(p["scores"])
            pred_labels = np.asarray(p["labels"])

            gt = seq.gt(t)
            gt_boxes = gt["boxes"]
            gt_labels = gt["labels"]'''

            pred_boxes = to_numpy(p["boxes"]).astype(np.float32).reshape(-1, 4)
            pred_scores = to_numpy(p["scores"]).astype(np.float32).reshape(-1)
            pred_labels = to_numpy(p["labels"]).astype(np.int64).reshape(-1)

            # drop predictions in ignored regions
            keep = outside_ignored(seq, pred_boxes, t)
            pred_boxes, pred_scores, pred_labels = pred_boxes[keep], pred_scores[keep], pred_labels[keep]

            # drop ground truth in ignored regions
            gt = seq.gt(t)
            valid = ~gt["ignored"]
            gt_boxes = gt["boxes"][valid]
            gt_labels = gt["labels"][valid]

            res = analyze_frame(gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores, iou_thresh=iou_thresh)

            records.append({
                "seq": seq,
                "seq_name": getattr(seq, "name", str(id(seq))),
                "t": t,
                "weather": weather,
                "gt_boxes": np.asarray(gt_boxes),
                "gt_labels": np.asarray(gt_labels),
                "pred_boxes": pred_boxes,
                "pred_labels": pred_labels,
                "pred_scores": pred_scores,
                "error_score": res["error_score"],
                "num_fp": len(res["fps"]),
                "num_fn": len(res["fns"]),
                "num_conf": len(res["confusions"]),
                "res": res,
            })

    return records


def show_frames(records_subset, class_names, read_frames_fn, max_show=4):
    """Lê apenas os frames selecionados com `read_frames_fn` e mostra GT vs. Pred."""
    selected = records_subset[:max_show]
    by_seq = {}
    for idx, rec in enumerate(selected):
        by_seq.setdefault(id(rec["seq"]), (rec["seq"], {}))[1][rec["t"]] = (idx, rec)

    rendered = [None] * len(selected)
    for seq, target_ts in by_seq.values():
        for t, frame_bgr in read_frames_fn(seq.video_path, sorted(target_ts.keys())):
            idx, rec = target_ts[t]
            rendered[idx] = (
                rec,
                draw_gt_and_preds(
                    frame_bgr,
                    rec["gt_boxes"], rec["gt_labels"],
                    rec["pred_boxes"], rec["pred_labels"], rec["pred_scores"],
                    class_names=class_names,
                ),
            )

    cols = 2
    rows = (len(rendered) + 1) // 2
    _, axes = plt.subplots(rows, cols, figsize=(16, 5 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, item in zip(axes, rendered):
        if item is None:
            continue
        rec, vis_rgb = item
        ax.imshow(vis_rgb)
        ax.set_title(
            f"{rec['seq_name']} | t={rec['t']} | {rec['weather']} | "
            f"FP:{rec['num_fp']} FN:{rec['num_fn']} Conf:{rec['num_conf']}"
        )
        ax.axis("off")

    for ax in axes[len(rendered):]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def summarize_errors(records, class_names):
    """Resume erros por meteorologia, tipo e tamanho de veículo falhado (FN)."""
    by_weather = defaultdict(lambda: {"frames": 0, "fp": 0, "fn": 0, "conf": 0})
    fn_areas = []
    conf_pairs = defaultdict(int)

    for r in records:
        w = r["weather"]
        by_weather[w]["frames"] += 1
        by_weather[w]["fp"] += r["num_fp"]
        by_weather[w]["fn"] += r["num_fn"]
        by_weather[w]["conf"] += r["num_conf"]

        for fn in r["res"]["fns"]:
            fn_areas.append(fn["area"])

        for c in r["res"]["confusions"]:
            pair = f"{class_names[c['gt_label']]} -> {class_names[c['pred_label']]}"
            conf_pairs[pair] += 1

    print("=== Erros por meteorologia ===")
    for w, d in by_weather.items():
        total = d["fp"] + d["fn"] + d["conf"]
        print(f"{w:8s} | frames: {d['frames']:4d} | FP: {d['fp']:4d} | FN: {d['fn']:4d} | Conf: {d['conf']:4d} | Total: {total:4d}")

    if fn_areas:
        q25, q50, q75 = np.percentile(fn_areas, [25, 50, 75])
        print("\n=== Área dos veículos falhados (FN, em px²) ===")
        print(f"Mediana: {q50:.0f} px² | P25: {q25:.0f} px² | P75: {q75:.0f} px²")

    if conf_pairs:
        print("\n=== Confusões de classe mais comuns (GT -> Pred) ===")
        for pair, cnt in sorted(conf_pairs.items(), key=lambda x: -x[1])[:8]:
            print(f"  {pair}: {cnt}")


def pick_diverse_examples(records, key_fn, n_examples=4, max_per_seq=1):
    """Seleciona os melhores exemplos segundo `key_fn`, evitando repetir a mesma sequência."""
    ranked = sorted(records, key=key_fn, reverse=True)
    seq_counts = defaultdict(int)
    chosen = []

    for r in ranked:
        if key_fn(r) <= 0:
            break
        sname = r["seq_name"]
        if seq_counts[sname] < max_per_seq:
            chosen.append(r)
            seq_counts[sname] += 1
            if len(chosen) >= n_examples:
                break

    return chosen