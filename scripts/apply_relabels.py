#!/usr/bin/env python3
"""
Apply reviewed pre-filled labels into the YOLO dataset (data/).

Workflow:
  1. Review each overlay in relabel_review/review/ (green = existing, red = ADDED
     candidate with its line number + confidence).
  2. To REJECT a candidate box, delete its line in the matching file under
     relabel_review/labels_prefilled/<stem>.txt (line numbers shown on the overlay).
     Candidates were appended AFTER the existing lines, so line N on the overlay
     is line N in the file.
  3. Run:  python scripts/apply_relabels.py          (dry-run: shows what changes)
           python scripts/apply_relabels.py --apply  (writes into data/, backs up originals)
"""
import argparse
import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REVIEW = ROOT / "relabel_review"
DATA = ROOT / "data"
BACKUP = ROOT / "relabel_review" / "original_labels_backup"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="write changes (default: dry-run)")
    args = ap.parse_args()

    manifest = list(csv.DictReader(open(REVIEW / "manifest.csv")))
    changed = 0
    added_total = 0
    for row in manifest:
        stem, split = row["stem"], row["split"]
        src = REVIEW / "labels_prefilled" / f"{stem}.txt"
        dst = DATA / split / "labels" / f"{stem}.txt"
        if not src.exists():
            print(f"  SKIP (no prefilled file): {stem}")
            continue
        new = src.read_text().strip()
        old = dst.read_text().strip() if dst.exists() else ""
        n_new = len([l for l in new.splitlines() if l.strip()])
        n_old = len([l for l in old.splitlines() if l.strip()])
        if new == old:
            continue
        changed += 1
        added_total += n_new - n_old
        print(f"  {split:5s} {stem[:44]:44s} {n_old} -> {n_new} boxes")
        if args.apply:
            BACKUP.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                shutil.copy2(dst, BACKUP / f"{split}__{stem}.txt")
            dst.write_text(new + "\n")

    mode = "APPLIED" if args.apply else "DRY-RUN (use --apply to write)"
    print(f"\n{mode}: {changed} label files updated, net +{added_total} boxes")
    if args.apply:
        print(f"Originals backed up to {BACKUP}")


if __name__ == "__main__":
    main()
