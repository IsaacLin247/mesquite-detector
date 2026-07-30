#!/usr/bin/env python3
"""
Run the trained mesquite detector on new UAV images (local, CPU is fine for inference).

Setup (once):
    python3.12 -m venv .venv && source .venv/bin/activate
    pip install ultralytics

Usage:
    python scripts/predict.py --weights best.pt --source path/to/images_or_image.jpg
    python scripts/predict.py --weights best.pt --source new_flight/ --conf 0.3 --save-crops

Outputs annotated images (and an optional per-image count summary) under runs/predict/.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="best.pt", help="path to trained best.pt")
    ap.add_argument("--source", required=True, help="image, folder, or glob")
    ap.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--save-crops", action="store_true", help="also save cropped detections")
    args = ap.parse_args()

    model = YOLO(args.weights)
    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        save=True,
        save_crop=args.save_crops,
        project="runs",
        name="predict",
        exist_ok=True,
    )

    total = 0
    print("\nPer-image mesquite counts:")
    for r in results:
        n = len(r.boxes)
        total += n
        print(f"  {Path(r.path).name}: {n}")
    print(f"\nTotal mesquite detected: {total} across {len(results)} image(s)")
    print(f"Annotated images saved under runs/predict/")


if __name__ == "__main__":
    main()
