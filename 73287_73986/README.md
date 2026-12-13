# Project Stage 2 - group 73287_73986

Vehicle detection and tracking on **UA-DETRAC** using YOLO26n (zero-shot vs. fine-tuned) and ByteTrack, including resolution ablation, tracker tuning, and error/ID-switch analysis in `project2.ipynb`. Our workflow was heavily code-driven inside `project2.ipynb`, which served as the main guide throughout development before we reorganized the structure and outputs at the end for clarity.

## Environment and setup

Run all commands and notebook cells from this folder (`73287_73986`).

```bash
pip install ultralytics "torchmetrics[detection]" opencv-python PyYAML matplotlib

```

Ensure PyTorch and torchvision are installed for your environment, and that the dataset is available at `../uadetrac_cv` (do not include the dataset in the submission).

## How to reproduce (in order)

1. **Run sanity checks:**
```bash
python tests/test_detection_metrics.py
python tests/test_tracking_metrics.py
python tests/test_data.py --data ../uadetrac_cv

```


2. **Fine-tune the detector:** run the fine-tuning cell in `project2.ipynb` (YOLO26n initialized from `yolo26n.pt`, 30 epochs, `imgsz=640`) or load our best trained model from `runs/runs/ft_full/weights/best.pt`.
3. **Run detection, tracking, ablations, and analysis cells** in `project2.ipynb` (using saved results in `../output/` when available to avoid re-running long sweeps).
4. **Validate final test outputs before submission:**
```bash
python evaluate.py --split test --dets ../output/detections/test
python evaluate.py --split test --tracks ../output/tracks/test
python tests/check_results.py --split test --dets ../output/detections/test --tracks ../output/tracks/test

```

## Final detector weights and key files

| Path | Description |
| --- | --- |
| `runs/runs/ft_full/weights/best.pt` | Final fine-tuned YOLO26n weights |
| `yolo26n.pt` | Pretrained COCO YOLO26n weights |
| `best_tracker.yaml` | Selected ByteTrack config (`h=0.35, l=0, n=0.55, t=90, m=0.7`) |
| `error_analysis.py` |	Helper functions for frame-level FP/FN/confusion analysis, error summaries, example selection, and GT vs. prediction visualization
| `project2.ipynb` | Main notebook with experiments, ablations, and error/tracking analysis |

For the given helper modules (`detrac.py`, `det_metrics.py`, `track_metrics.py`, `evaluate.py`) and test scripts, see the base project files.

## Output files (`../output/`) by experiment

| Path in `../output/` | Experiment / purpose |
| --- | --- |
| `detections_zs_conf0_01/val/` | Zero-shot detection on `val` (`conf=0.01`) |
| `detections_zs_conf0_25/{val,test}/` | Zero-shot detection (`conf=0.25`) |
| `detections_ft_full/{val,test}/` | Fine-tuned detection (`conf=0.25`) |
| `detections_imgsz/{val,test}/{640,960,1280}/` | Detector resolution ablation |
| `tracks/val/` & `tracks_ft_default/test/` | Fine-tuned detector with default ByteTrack |
| `tracks_ft_tuned/test/` | Fine-tuned detector with tuned ByteTrack on `test` |
| `tracks_zs_default/{val,test}/` & `tracks_zs_tuned/{val,test}/` | Zero-shot tracking (default and tuned) |
| `tracks_tune/<config>/` & `tune_results.json` | Tracker grid search predictions and saved metrics |
| `best_tracker_out/` | Validation tracking predictions using `best_tracker.yaml` |
| `videos/` | Generated videos with detections, ground-truth and tracks |
