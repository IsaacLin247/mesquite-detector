# Mesquite Detector

A computer-vision model that automatically detects **mesquite** plants in nadir
(top-down) imagery captured by a UAV hovering ~3 m above the ground. Built by
fine-tuning [Ultralytics YOLO11](https://docs.ultralytics.com/).

**[Download the dataset (ZIP, 488 MiB)](https://github.com/IsaacLin247/mesquite-detector/releases/download/dataset-v4-yolo/mesquite_yolo_dataset.zip)** · [Dataset documentation](dataset/README.md) · [Original technical report](report/mesquite_report.pdf)

## Dataset

The [GitHub release](https://github.com/IsaacLin247/mesquite-detector/releases/tag/dataset-v4-yolo)
contains all 532 drone images (374 train, 105 validation, 53 test). The ZIP
includes the original 871 annotations in COCO and YOLO formats. The default
YOLO folders contain 969 boxes, including 98 model-proposed additions that
have yet to be independently verified. See [changes by image](dataset/label_changes.csv).

## Reading the original report

The report used different labels and evaluation units for the two runs.
These historical scores cannot establish a 42% improvement on full images.
Some training and test frames also show the same ground, so the results
are exploratory.

| Metric | Baseline · full images, original labels | Tiled model · tiles, updated labels |
|---|---:|---:|
| mAP@0.5 | 0.517 | 0.735 |
| mAP@0.5:0.95 | 0.201 | 0.340 |
| Precision | 0.599 | 0.756 |
| Recall | 0.588 | 0.639 |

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
dataset/              # annotation history, license, and ZIP checksum
data.yaml             # dataset configuration template (single class: Mesquite)
report/
  mesquite_report.pdf # the full technical write-up
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA GPU is strongly recommended for training (inference runs fine on CPU).

## Usage

The [Colab notebook](notebooks/mesquite_train_colab.ipynb) downloads and verifies
the dataset automatically. For local training, follow the steps below.

**1. Download the data** from the repository root. Use an empty `data/`
directory so different label versions stay separate.

```bash
curl -fL -O https://github.com/IsaacLin247/mesquite-detector/releases/download/dataset-v4-yolo/mesquite_yolo_dataset.zip
sha256sum -c dataset/SHA256SUMS && unzip -q mesquite_yolo_dataset.zip -d data
```

The files are ready for training. To use the original 871 boxes instead,
follow the [original-label instructions](dataset/README.md#which-labels-to-use).

**2. Train:**
```bash
python training/train.py --data data/data.yaml --model yolo11m.pt --imgsz 1024 --epochs 300
```
This writes training curves, a test-set evaluation, and a plain-language results
summary to the run directory.

**3. Train on tiled data:**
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

The code uses the [MIT license](LICENSE). The [Mesquite Detector v4 dataset](https://universe.roboflow.com/anays-workspace-iow7s/mesquite-detector)
is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
