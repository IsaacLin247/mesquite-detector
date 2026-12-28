# Mesquite Detector dataset

[Download the dataset ZIP](https://github.com/IsaacLin247/mesquite-detector/releases/download/dataset-v4-yolo/mesquite_yolo_dataset.zip) · [GitHub release](https://github.com/IsaacLin247/mesquite-detector/releases/tag/dataset-v4-yolo)

The archive contains 532 top-down drone photographs at 2048 × 1536 pixels.
Each photograph has one YOLO text file. An empty file means that no mesquite
was annotated in that frame. Each row gives the class ID (`0` for Mesquite),
center x, center y, width and height, normalized by the image dimensions.

| Split | Images | Original boxes | Added boxes | Current boxes |
| --- | ---: | ---: | ---: | ---: |
| Train | 374 | 595 | 69 | 664 |
| Validation | 105 | 196 | 22 | 218 |
| Test | 53 | 80 | 7 | 87 |
| **Total** | **532** | **871** | **98** | **969** |

## Which labels to use

The default folders (`train/`, `val/`, `test/`) contain the **current** labels.
The project appended 98 model-proposed boxes to the original annotations
across 73 images. The additions lack independent verification.
[label_changes.csv](label_changes.csv) lists each affected image, the number of
original boxes, the number added and the proposal confidence scores.

The ZIP also includes the **original** labels in two formats. The files in
`original_yolo/` are the original boxes converted to YOLO. The three JSON files
under `original_coco/` are unchanged Roboflow COCO annotations. The COCO
`valid` split corresponds to `val` in YOLO. Both versions use the same images.

To use the current labels, extract the ZIP into an empty `data/` directory in
the repository and train with `--data data/data.yaml`. To use the original
labels in a separate directory, run these commands from the repository root
before training. This creates a copy of the images with the original YOLO labels.

```bash
mkdir data_original
cp data/data.yaml data_original/
for split in train val test; do
    mkdir "data_original/$split"
    cp -R "data/original_yolo/$split/labels" "data_original/$split/"
    cp -R "data/$split/images" "data_original/$split/images"
done
```

Then pass `--data data_original/data.yaml` to `training/train.py`.

## Evaluation limits

Some training and test frames show overlapping ground. Model selection also
used the test split, and seven of the added boxes are on test images. Treat
scores on these splits as exploratory. For a fair model comparison, use the
same label version and score predictions on the same full frames after
merging any tiles. Testing transfer to new sites requires independent surveys.

## Source and license

[Mesquite Detector v4](https://universe.roboflow.com/anays-workspace-iow7s/mesquite-detector)
was provided by a Roboflow user in the `anays-workspace-iow7s` workspace.
The COCO export is dated July 13, 2026. The dataset is distributed under
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
The original attribution is included in `original_coco/README.dataset.txt`.

This release preserves the exported JPEGs and original split assignments.
The conversion clips boxes to image bounds, maps COCO category 1 to YOLO
class 0 and normalizes coordinates to six decimals. Only the current label
set includes the model proposals described above.
