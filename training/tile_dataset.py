#!/usr/bin/env python3
"""Cut each 2048x1536 image into a 2x2 grid of overlapping tiles and remap labels.

Data-manipulation experiment: tiles give each mesquite ~2x the pixels at a fixed
training imgsz, which should help small/faint plants. A box is kept in a tile if
>=30% of its area falls inside; coordinates are clipped to the tile.

Usage: python tile_dataset.py data data_tiled
"""
import sys
from pathlib import Path

from PIL import Image

OVERLAP = 128  # px overlap between tiles so boxes on seams survive
KEEP_FRAC = 0.30


def tiles_for(W, H):
    tw, th = W // 2 + OVERLAP, H // 2 + OVERLAP
    return [
        (0, 0, tw, th),
        (W - tw, 0, W, th),
        (0, H - th, tw, H),
        (W - tw, H - th, W, H),
    ]


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    for split in ["train", "val", "test"]:
        (dst / split / "images").mkdir(parents=True, exist_ok=True)
        (dst / split / "labels").mkdir(parents=True, exist_ok=True)
        n_img = n_box = 0
        for img_path in sorted((src / split / "images").glob("*.jpg")):
            im = Image.open(img_path)
            W, H = im.size
            lbl = src / split / "labels" / (img_path.stem + ".txt")
            boxes = []
            if lbl.exists():
                for ln in lbl.read_text().splitlines():
                    if not ln.strip():
                        continue
                    _, xc, yc, bw, bh = (float(v) for v in ln.split())
                    boxes.append([(xc - bw / 2) * W, (yc - bh / 2) * H,
                                  (xc + bw / 2) * W, (yc + bh / 2) * H])
            for ti, (x1, y1, x2, y2) in enumerate(tiles_for(W, H)):
                tw, th = x2 - x1, y2 - y1
                lines = []
                for bx1, by1, bx2, by2 in boxes:
                    ix1, iy1 = max(bx1, x1), max(by1, y1)
                    ix2, iy2 = min(bx2, x2), min(by2, y2)
                    if ix2 <= ix1 or iy2 <= iy1:
                        continue
                    if (ix2 - ix1) * (iy2 - iy1) < KEEP_FRAC * (bx2 - bx1) * (by2 - by1):
                        continue
                    xc = ((ix1 + ix2) / 2 - x1) / tw
                    yc = ((iy1 + iy2) / 2 - y1) / th
                    bw = (ix2 - ix1) / tw
                    bh = (iy2 - iy1) / th
                    lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                stem = f"{img_path.stem}_t{ti}"
                im.crop((x1, y1, x2, y2)).save(dst / split / "images" / f"{stem}.jpg", quality=90)
                (dst / split / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n")
                n_img += 1
                n_box += len(lines)
        print(f"{split}: {n_img} tiles, {n_box} boxes")

    (dst / "data.yaml").write_text(
        f"path: {dst}\ntrain: train/images\nval: val/images\ntest: test/images\n\nnc: 1\nnames: ['Mesquite']\n"
    )
    print("tiled data.yaml written")


if __name__ == "__main__":
    main()
