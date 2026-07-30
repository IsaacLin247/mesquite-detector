# Mesquite Detector

A computer-vision model that automatically detects **mesquite** plants in nadir
(top-down) imagery captured by a UAV hovering ~3 m above the ground. Built by
fine-tuning [Ultralytics YOLO11](https://docs.ultralytics.com/).

📄 **[Full write-up: `report/mesquite_report.pdf`](report/mesquite_report.pdf)** — the
problem, the data, the baseline, every improvement I tried, and the results.

## Headline results

| Metric | Baseline | Best model | Improvement |
|---|---|---|---|
| mAP@0.5 | 0.517 | **0.735** | **+42%** |
| mAP@0.5:0.95 | 0.201 | **0.340** | **+69%** |
| Precision | 0.599 | **0.756** | **+26%** |
| Recall | 0.588 | **0.639** | **+9%** |

The largest gains came from **data-centric** work — correcting 98 missed
annotations and training on image tiles — rather than from larger models.

## Repository layout

```
scripts/
  coco_to_yolo.py     # convert a Roboflow COCO export to YOLO format
  verify_labels.py    # sanity-check the conversion (round-trip + visual overlay)
  apply_relabels.py   # apply reviewed label corrections
  predict.py          # run a trained model on new images
  tiled_predict.py    # tiled (SAHI-style) inference — the deployment path
training/
  train.py            # train + evaluate a single model, with live progress plots
  tile_dataset.py     # cut images into a 2x2 grid of overlapping tiles
  run_one.py          # run one experiment from a JSON config
  run_experiments.py  # queue of experiments with health-gating + auto-evaluation
notebooks/
  mesquite_train_colab.ipynb   # train on a free Colab GPU
data.yaml             # dataset configuration (single class: Mesquite)
report/
  mesquite_report.pdf # the full technical write-up
```

> **Note:** the drone imagery itself is not included in this repo. The dataset is
> the Roboflow *Mesquite Detector* export (COCO format, 532 images, CC BY 4.0).
> Place it so the paths in `data.yaml` resolve, or run `scripts/coco_to_yolo.py`
> on a fresh export.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA GPU is strongly recommended for training (inference runs fine on CPU).

## Usage

**1. Prepare the data** (COCO → YOLO):
```bash
python scripts/coco_to_yolo.py --coco-root "Mesquite Detector.v4i.coco" --out-root data
python scripts/verify_labels.py        # optional integrity check
```

**2. Train:**
```bash
python training/train.py --data data/data.yaml --model yolo11m.pt --imgsz 1024 --epochs 300
```
This writes training curves, a test-set evaluation, and a plain-language results
summary to the run directory.

**3. Train the best configuration** (tiled data):
```bash
python training/tile_dataset.py data data_tiled
python training/train.py --data data_tiled/data.yaml --model yolo11m.pt --imgsz 1024 --epochs 300
```

**4. Run inference on new images:**
```bash
python scripts/tiled_predict.py --weights weights/best.pt --source path/to/images --conf 0.35
```

## Software

Trained with `ultralytics==8.3.204` (pinned for reproducibility), PyTorch 2.4 +
CUDA 12.4.

## License

Code: MIT (see [`LICENSE`](LICENSE)). Dataset: CC BY 4.0 (Roboflow).
