"""Evaluate a folder of result files (given code, do not change). This is what we run on your results.

    python evaluate.py --split val --dets ../output/detections/val
    python evaluate.py --split val --tracks ../output/tracks/val [--frame-step k]
"""
import argparse
import os

import det_metrics
import track_metrics
from detrac import eval_frames, load_split, read_predictions


def load(folder, seq):
    path = os.path.join(folder, seq.name + ".txt")
    if not os.path.exists(path):
        print(f"warning: {path} not found, evaluated as empty")
        return {}
    return read_predictions(path)


def evaluate_detections(seqs, folder, class_agnostic=False):
    """mAP on frames 1, 11, 21, ... per sequence, per weather and in total."""
    groups = [seq.name for seq in seqs] + sorted({seq.weather for seq in seqs}) + ["TOTAL"]
    evaluators = {g: det_metrics.DetectionEvaluator(class_agnostic) for g in groups}
    for seq in seqs:
        preds = load(folder, seq)
        for t in eval_frames(seq):
            p = preds.get(t, {"boxes": [], "scores": [], "labels": []})
            for g in [seq.name, seq.weather, "TOTAL"]:
                evaluators[g].add(seq, t, p["boxes"], p["scores"], p["labels"])
    rows = [(g, evaluators[g].compute()) for g in groups]
    det_metrics.print_det_table(rows, per_class=not class_agnostic)
    return dict(rows)


def evaluate_tracks(seqs, folder, frame_step=1, print=True):
    """HOTA, MOTA, IDF1, ... per sequence, per weather and in total. With frame_step k, only frames 1, 1+k, ...
    are evaluated (use it if you tracked every k-th frame)."""
    results = []
    for seq in seqs:
        frames = range(1, seq.num_frames + 1, frame_step)
        results.append(track_metrics.evaluate_sequence(seq, load(folder, seq), frames))
    rows = [(r["name"], track_metrics.summarize(r)) for r in results]
    for weather in sorted({seq.weather for seq in seqs}):
        same_weather = [r for r in results if r["weather"] == weather]
        rows.append((weather, track_metrics.summarize(track_metrics.combine(same_weather))))
    rows.append(("TOTAL", track_metrics.summarize(track_metrics.combine(results))))
    if(print):
        track_metrics.print_track_table(rows)
    return dict(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.join("..", "uadetrac_cv"), help="dataset folder")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--dets", help="folder with detection files")
    parser.add_argument("--tracks", help="folder with tracking files")
    parser.add_argument("--class-agnostic", action="store_true", help="detection: ignore the classes")
    parser.add_argument("--frame-step", type=int, default=1, help="tracking: evaluate every k-th frame only")
    args = parser.parse_args()

    seqs = load_split(args.data, args.split)
    if args.dets:
        print(f"Detection ({args.split}, {args.dets})")
        evaluate_detections(seqs, args.dets, args.class_agnostic)
    if args.tracks:
        print(f"Tracking ({args.split}, {args.tracks})")
        evaluate_tracks(seqs, args.tracks, args.frame_step)


if __name__ == "__main__":
    main()
