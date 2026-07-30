#!/usr/bin/env python3
"""
Tiled (SAHI-style) inference for the mesquite detector.

Matches the TILED_M training scheme: each image is cut into a 2x2 grid of
overlapping tiles (128 px overlap), the model runs on each tile, and detections
are mapped back to full-image coordinates and merged with cross-tile NMS.

Usage:
    .venv/bin/python scripts/tiled_predict.py \
        --weights weights/best.pt \
        --source data/test/images --out runs/tiled_predict --conf 0.35

Outputs annotated full-frame images + a per-image count summary (CSV + stdout).
"""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw
from ultralytics import YOLO

OVERLAP = 128  # must match tile_dataset.py


def tiles_for(W, H):
    tw, th = W // 2 + OVERLAP, H // 2 + OVERLAP
    return [
        (0, 0, tw, th),
        (W - tw, 0, W, th),
        (0, H - th, tw, H),
        (W - tw, H - th, W, H),
    ]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def nms(dets, thr=0.45):
    """dets: list of (x1,y1,x2,y2,conf) in full-image coords."""
    dets = sorted(dets, key=lambda d: d[4], reverse=True)
    kept = []
    for d in dets:
        if all(iou(d, k) < thr for k in kept):
            kept.append(d)
    return kept


def predict_image(model, img_path, imgsz, conf):
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    dets = []
    for x1, y1, x2, y2 in tiles_for(W, H):
        tile = im.crop((x1, y1, x2, y2))
        r = model.predict(tile, imgsz=imgsz, conf=conf, verbose=False)[0]
        for (bx1, by1, bx2, by2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            dets.append((bx1 + x1, by1 + y1, bx2 + x1, by2 + y1, c))
    return im, nms(dets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/best.pt")
    ap.add_argument("--source", required=True, help="image file or folder")
    ap.add_argument("--out", default="runs/tiled_predict")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=1024)
    args = ap.parse_args()

    src = Path(args.source)
    paths = sorted(src.glob("*.jpg")) if src.is_dir() else [src]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    rows = []
    total = 0
    for p in paths:
        im, dets = predict_image(model, p, args.imgsz, args.conf)
        d = ImageDraw.Draw(im)
        for x1, y1, x2, y2, c in dets:
            d.rectangle([x1, y1, x2, y2], outline=(255, 40, 40), width=6)
            d.text((x1 + 8, y1 + 8), f"{c:.2f}", fill=(255, 220, 0))
        im.save(out / p.name, quality=90)
        rows.append((p.name, len(dets)))
        total += len(dets)
        print(f"  {p.name}: {len(dets)} mesquite")

    with open(out / "counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "mesquite_count"])
        w.writerows(rows)
    print(f"\nTotal: {total} detections across {len(paths)} image(s)")
    print(f"Annotated images + counts.csv -> {out}/")


if __name__ == "__main__":
    main()
