# Project Stage 2 - group 50000_60000

Rename this folder with your student numbers (smaller first) and replace this file with your own README:
how to reproduce your main numbers (the commands, in order), where the weights of your final detector are, and
which result files in `../output` correspond to which experiment of the report.

## Given files (do not change)

| File | Contents |
| --- | --- |
| `detrac.py` | `load_split`, `Sequence` (ground truth per frame, ignored regions, don't-care boxes), `read_frames`, `eval_frames`, `draw_boxes`, `write_video`, `write_predictions` / `read_predictions` |
| `det_metrics.py` | `DetectionEvaluator` (mAP with torchmetrics, per class and size), `match_detections`, `print_det_table` |
| `track_metrics.py` | `evaluate_sequence`, `summarize`, `combine` (HOTA, MOTA, IDF1, ...), `print_track_table` |
| `evaluate.py` | `python evaluate.py --split val --dets ../output/detections/val` (or `--tracks ...`) |
| `project2.ipynb` | starting notebook: data loading, a check of the evaluation code, TODO sections |

## Tests (run them from this folder)

| Command | What it checks |
| --- | --- |
| `python tests/test_detection_metrics.py` | mAP on small made-up examples (perfect, missed vehicles, wrong class, ignored regions) |
| `python tests/test_tracking_metrics.py` | HOTA, MOTA, IDF1 on small made-up examples (identity switch, misses, false positives) |
| `python tests/test_data.py --data ../uadetrac_cv` | the dataset is complete, and the ground truth gets perfect scores |
| `python tests/check_results.py --split test --dets ../output/detections/test --tracks ../output/tracks/test` | the format of your result files, before you submit |

Requirements: PyTorch and torchvision (as in the labs), plus `pip install ultralytics "torchmetrics[detection]"` (the `[detection]` extra installs `pycocotools`, needed for mAP).
