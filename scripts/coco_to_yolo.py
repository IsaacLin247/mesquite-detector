#!/usr/bin/env python3
"""
Convert the Roboflow "Mesquite Detector" COCO export into Ultralytics YOLO format.

COCO bbox  = [x_min, y_min, width, height]  (absolute pixels)
YOLO label = "<class> <x_center> <y_center> <width> <height>"  (normalized 0-1)

The Roboflow export has two categories:
    id 0 -> "Mesquite-Detector" (placeholder supercategory, never used)
    id 1 -> "Mesquite"          (all annotations use this)
We collapse this to a single class: 0 -> "Mesquite".

Images with zero annotations are kept as explicit background negatives
(an empty label .txt is written), which improves precision.

Usage:
    python scripts/coco_to_yolo.py \
        --coco-root "Mesquite Detector.v4i.coco" \
        --out-root  data
"""
import argparse
import json
import shutil
from pathlib import Path

# COCO category_id -> YOLO class index. Everything mesquite -> 0.
CATEGORY_TO_CLASS = {1: 0}
CLASS_NAMES = ["Mesquite"]


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def convert_split(split_dir: Path, out_dir: Path) -> dict:
    ann_path = split_dir / "_annotations.coco.json"
    coco = json.loads(ann_path.read_text())

    images = {img["id"]: img for img in coco["images"]}
    # image_id -> list of YOLO label lines
    labels: dict[int, list[str]] = {img_id: [] for img_id in images}

    skipped = 0
    for ann in coco["annotations"]:
        cls = CATEGORY_TO_CLASS.get(ann["category_id"])
        if cls is None:
            skipped += 1
            continue
        img = images[ann["image_id"]]
        W, H = img["width"], img["height"]
        x, y, w, h = ann["bbox"]
        # Clamp the box to the image, then convert to normalized center form.
        x1 = max(0.0, x)
        y1 = max(0.0, y)
        x2 = min(float(W), x + w)
        y2 = min(float(H), y + h)
        if x2 <= x1 or y2 <= y1:
            skipped += 1
            continue
        xc = clamp01(((x1 + x2) / 2) / W)
        yc = clamp01(((y1 + y2) / 2) / H)
        bw = clamp01((x2 - x1) / W)
        bh = clamp01((y2 - y1) / H)
        labels[ann["image_id"]].append(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    img_out = out_dir / "images"
    lbl_out = out_dir / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    n_images = n_boxes = n_backgrounds = 0
    for img_id, img in images.items():
        src = split_dir / img["file_name"]
        if not src.exists():
            print(f"  WARN: missing image file {src.name}")
            continue
        shutil.copy2(src, img_out / img["file_name"])
        stem = Path(img["file_name"]).stem
        lines = labels[img_id]
        (lbl_out / f"{stem}.txt").write_text("\n".join(lines))
        n_images += 1
        n_boxes += len(lines)
        if not lines:
            n_backgrounds += 1

    return {
        "images": n_images,
        "boxes": n_boxes,
        "backgrounds": n_backgrounds,
        "skipped_anns": skipped,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco-root", default="Mesquite Detector.v4i.coco")
    ap.add_argument("--out-root", default="data")
    args = ap.parse_args()

    coco_root = Path(args.coco_root)
    out_root = Path(args.out_root)

    # Roboflow uses "valid"; YOLO data.yaml conventionally calls it "val".
    split_map = {"train": "train", "valid": "val", "test": "test"}

    stats = {}
    for src_split, dst_split in split_map.items():
        src_dir = coco_root / src_split
        if not src_dir.exists():
            print(f"Skipping missing split: {src_dir}")
            continue
        print(f"Converting {src_split} -> {dst_split} ...")
        stats[dst_split] = convert_split(src_dir, out_root / dst_split)

    # Write data.yaml
    yaml_lines = [
        "# Ultralytics YOLO dataset config for the Mesquite detector",
        "# Paths are relative to this file's directory.",
        "path: .",
        "train: train/images",
        "val: val/images",
        "test: test/images",
        "",
        f"nc: {len(CLASS_NAMES)}",
        f"names: {CLASS_NAMES}",
        "",
    ]
    (out_root / "data.yaml").write_text("\n".join(yaml_lines))

    print("\n=== Conversion summary ===")
    for split, s in stats.items():
        print(
            f"{split:5s}: {s['images']:4d} imgs | {s['boxes']:4d} boxes | "
            f"{s['backgrounds']:3d} backgrounds | {s['skipped_anns']} skipped anns"
        )
    print(f"\nWrote {out_root/'data.yaml'}")


if __name__ == "__main__":
    main()
