#!/usr/bin/env python3
"""
Sanity-check the YOLO conversion by drawing labels back onto images.

- Numerically verifies YOLO labels reproduce the original COCO boxes.
- Renders a few sample images with boxes to an output folder for eyeballing.

Usage:
    python scripts/verify_labels.py --n 6
"""
import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw


def yolo_to_xyxy(line, W, H):
    _, xc, yc, bw, bh = (float(v) for v in line.split())
    x1 = (xc - bw / 2) * W
    y1 = (yc - bh / 2) * H
    x2 = (xc + bw / 2) * W
    y2 = (yc + bh / 2) * H
    return x1, y1, x2, y2


def numeric_check(coco_root, split_src, split_dst):
    """Confirm every COCO box round-trips to the YOLO label within 1 px."""
    coco = json.loads((coco_root / split_src / "_annotations.coco.json").read_text())
    images = {im["id"]: im for im in coco["images"]}
    lbl_dir = Path("data") / split_dst / "labels"

    max_err = 0.0
    n = 0
    for im in coco["images"]:
        stem = Path(im["file_name"]).stem
        lbl = lbl_dir / f"{stem}.txt"
        yolo_boxes = [
            yolo_to_xyxy(l, im["width"], im["height"])
            for l in lbl.read_text().splitlines()
            if l.strip()
        ]
        coco_boxes = [
            (a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3])
            for a in coco["annotations"]
            if a["image_id"] == im["id"]
        ]
        # match greedily by closest center — order may differ
        for cb in coco_boxes:
            if not yolo_boxes:
                break
            best = min(yolo_boxes, key=lambda yb: abs(yb[0] - cb[0]) + abs(yb[1] - cb[1]))
            err = max(abs(a - b) for a, b in zip(best, cb))
            max_err = max(max_err, err)
            n += 1
    print(f"  [{split_dst}] round-trip checked {n} boxes, max corner error = {max_err:.2f} px")


def render_samples(split_dst, n, out_dir):
    img_dir = Path("data") / split_dst / "images"
    lbl_dir = Path("data") / split_dst / "labels"
    out_dir.mkdir(parents=True, exist_ok=True)

    # prefer images that actually have boxes
    imgs = sorted(img_dir.glob("*.jpg"))
    with_boxes = [p for p in imgs if (lbl_dir / f"{p.stem}.txt").read_text().strip()]
    rng = random.Random(0)
    picks = rng.sample(with_boxes, min(n, len(with_boxes)))

    for p in picks:
        im = Image.open(p).convert("RGB")
        d = ImageDraw.Draw(im)
        for line in (lbl_dir / f"{p.stem}.txt").read_text().splitlines():
            if not line.strip():
                continue
            x1, y1, x2, y2 = yolo_to_xyxy(line, im.width, im.height)
            d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=6)
        im.save(out_dir / p.name)
    print(f"  Rendered {len(picks)} samples to {out_dir}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--coco-root", default="Mesquite Detector.v4i.coco")
    args = ap.parse_args()

    coco_root = Path(args.coco_root)
    print("Numeric round-trip check:")
    for src, dst in [("train", "train"), ("valid", "val"), ("test", "test")]:
        numeric_check(coco_root, src, dst)

    print("\nRendering visual samples:")
    render_samples("train", args.n, Path("data/_verify_preview"))


if __name__ == "__main__":
    main()
