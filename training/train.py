#!/usr/bin/env python3
"""
Train the mesquite YOLO11 detector on a GPU machine.

Extras beyond a plain train:
  * progress.png            — regenerated EVERY epoch (loss curves + val metrics).
                              Open it in JupyterLab to watch training live.
  * RESULTS_SUMMARY.txt      — written at the end: a plain-language report of the
                              final results (test metrics, confusion-matrix TP/FP/FN,
                              best epoch, per-image misses/over-detections). Send this
                              file back for advice on improving the model.

Self-correcting: rewrites the dataset yaml's `path:` to an absolute location before
training, so Ultralytics resolves train/val/test correctly no matter where you unzipped
the data (a relative `path:` otherwise resolves against ~/datasets — the #1 gotcha).

Usage (from the unzipped bundle dir):
    python train.py --data data.yaml

Common overrides:
    --model yolo11m.pt      # more accuracy, slower
    --imgsz 640             # if you hit GPU-memory limits
    --epochs 200 --batch 32
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

import matplotlib
matplotlib.use("Agg")  # headless pod
import matplotlib.pyplot as plt
import pandas as pd


# ----------------------------- dataset yaml fix ----------------------------- #
def fix_yaml_path(data_yaml: Path) -> Path:
    data_yaml = data_yaml.resolve()
    cfg = yaml.safe_load(data_yaml.read_text())
    cfg["path"] = str(data_yaml.parent)
    data_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"data.yaml path -> {cfg['path']}")
    return data_yaml


def dataset_stats(data_dir: Path) -> dict:
    stats = {}
    for split in ["train", "val", "test"]:
        img_dir, lbl_dir = data_dir / split / "images", data_dir / split / "labels"
        if not img_dir.exists():
            continue
        imgs = list(img_dir.glob("*.jpg"))
        boxes = bg = 0
        for im in imgs:
            lf = lbl_dir / f"{im.stem}.txt"
            n = len([l for l in lf.read_text().splitlines() if l.strip()]) if lf.exists() else 0
            boxes += n
            bg += (n == 0)
        stats[split] = dict(images=len(imgs), boxes=boxes, backgrounds=bg)
    return stats


# ------------------------- live per-epoch progress plot --------------------- #
def plot_progress(save_dir: Path):
    csv = Path(save_dir) / "results.csv"
    if not csv.exists():
        return
    try:
        df = pd.read_csv(csv)
    except Exception:
        return
    df.columns = [c.strip() for c in df.columns]
    if "epoch" not in df.columns or len(df) == 0:
        return
    ep = df["epoch"]

    def col(sub):
        for c in df.columns:
            if sub in c:
                return df[c]
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for name, sub in [("train box", "train/box_loss"), ("train cls", "train/cls_loss"),
                      ("val box", "val/box_loss"), ("val cls", "val/cls_loss")]:
        y = col(sub)
        if y is not None:
            ax1.plot(ep, y, label=name)
    ax1.set_title("Losses"); ax1.set_xlabel("epoch"); ax1.grid(alpha=.3); ax1.legend()

    for name, sub in [("precision", "metrics/precision"), ("recall", "metrics/recall"),
                      ("mAP50", "metrics/mAP50(B)"), ("mAP50-95", "metrics/mAP50-95(B)")]:
        y = col(sub)
        if y is not None:
            ax2.plot(ep, y, label=name)
    ax2.set_title("Validation metrics"); ax2.set_xlabel("epoch")
    ax2.set_ylim(0, 1); ax2.grid(alpha=.3); ax2.legend()

    fig.suptitle(f"Mesquite training — through epoch {int(ep.iloc[-1])}")
    fig.tight_layout()
    fig.savefig(Path(save_dir) / "progress.png", dpi=110)
    plt.close(fig)


# --------------------------- per-image error proxy -------------------------- #
def per_image_counts(model, data_dir: Path, imgsz: int, conf: float = 0.25):
    """Count-based proxy: GT boxes vs detected boxes per test image (not IoU-matched)."""
    img_dir, lbl_dir = data_dir / "test" / "images", data_dir / "test" / "labels"
    rows = []
    for im in sorted(img_dir.glob("*.jpg")):
        lf = lbl_dir / f"{im.stem}.txt"
        gt = len([l for l in lf.read_text().splitlines() if l.strip()]) if lf.exists() else 0
        r = model.predict(str(im), imgsz=imgsz, conf=conf, verbose=False)[0]
        rows.append((im.name, gt, len(r.boxes)))
    return rows


# ------------------------------- results report ----------------------------- #
def write_summary(path, *, cfg, ds, best_epoch, best_val_map, final_losses,
                  early_stopped, epochs_run, metrics, cm_counts, rows, conf):
    tp, fp, fn = cm_counts
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0

    under = [(n, g, d) for n, g, d in rows if d < g]   # missed some
    over = [(n, g, d) for n, g, d in rows if d > g]    # extra detections
    worst = sorted(rows, key=lambda x: abs(x[1] - x[2]), reverse=True)[:10]

    L = []
    A = L.append
    A("=" * 70)
    A("MESQUITE DETECTOR — TRAINING RESULTS SUMMARY")
    A(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    A("=" * 70)
    A("")
    A("HOW TO USE THIS FILE: review the metrics below to guide the next round of")
    A("model improvements. Everything needed is below.")
    A("")
    A("-" * 70)
    A("1. DATASET")
    A("-" * 70)
    for s in ("train", "val", "test"):
        if s in ds:
            d = ds[s]
            A(f"  {s:5s}: {d['images']:4d} images | {d['boxes']:4d} boxes | "
              f"{d['backgrounds']:3d} background-only")
    A("  Single class: Mesquite")
    A("")
    A("-" * 70)
    A("2. TRAINING CONFIG")
    A("-" * 70)
    for k, v in cfg.items():
        A(f"  {k:14s}: {v}")
    A("")
    A("-" * 70)
    A("3. TRAINING BEHAVIOR")
    A("-" * 70)
    A(f"  Epochs actually run : {epochs_run}"
      + ("  (early-stopped — val stopped improving)" if early_stopped else ""))
    A(f"  Best epoch          : {best_epoch}  (highest validation mAP50-95)")
    A(f"  Best val mAP50-95   : {best_val_map:.3f}")
    if final_losses:
        A(f"  Final train losses  : box {final_losses.get('train/box_loss','?')}, "
          f"cls {final_losses.get('train/cls_loss','?')}")
        A(f"  Final val   losses  : box {final_losses.get('val/box_loss','?')}, "
          f"cls {final_losses.get('val/cls_loss','?')}")
    A("  (See progress.png / results.png for the full curves.)")
    A("")
    A("-" * 70)
    A("4. TEST-SET METRICS  (held-out, never seen in training)")
    A("-" * 70)
    A(f"  mAP50-95 : {metrics.box.map:.3f}   <- main quality score (strict localization)")
    A(f"  mAP50    : {metrics.box.map50:.3f}   <- looser localization")
    A(f"  mAP75    : {metrics.box.map75:.3f}")
    A(f"  precision: {metrics.box.mp:.3f}   <- of all detections, fraction that were real")
    A(f"  recall   : {metrics.box.mr:.3f}   <- of all real mesquite, fraction found")
    sp = getattr(metrics, "speed", {}) or {}
    if sp:
        A(f"  speed    : {sp.get('inference', 0):.1f} ms/image inference")
    A("")
    A(f"  Confusion matrix @ conf={conf}, IoU=0.45  (object-level counts):")
    A(f"     True Positives  (correct)      : {tp}")
    A(f"     False Positives (false alarms) : {fp}")
    A(f"     False Negatives (missed)       : {fn}")
    A(f"     -> precision {p:.3f} | recall {r:.3f} | F1 {f1:.3f}")
    A("")
    A("-" * 70)
    A("5. PER-IMAGE BREAKDOWN  (test set; count-based proxy, conf=%.2f)" % conf)
    A("-" * 70)
    A(f"  Images where model MISSED mesquite (detected < labeled): {len(under)}")
    A(f"  Images with EXTRA detections      (detected > labeled): {len(over)}")
    A("  Worst 10 images by |labeled - detected|:")
    A(f"    {'image':<48} {'labeled':>8} {'detected':>9}")
    for n, g, d in worst:
        A(f"    {n[:46]:<48} {g:>8} {d:>9}")
    A("")
    A("-" * 70)
    A("6. PLAIN-LANGUAGE READ")
    A("-" * 70)
    if metrics.box.mr < 0.6:
        A("  * Recall is low — the model is MISSING real mesquite. Likely causes:")
        A("    small/edge plants, label gaps, or too few positive examples.")
    if metrics.box.mp < 0.6:
        A("  * Precision is low — many FALSE ALARMS. Likely causes: mesquite-lookalike")
        A("    forbs, or too few hard-negative background images.")
    if metrics.box.mp >= 0.6 and metrics.box.mr >= 0.6:
        A("  * Precision and recall are both reasonable for a first model on ~370")
        A("    training images. Headroom is mostly in more and cleaner data.")
    gap = best_val_map - metrics.box.map
    if gap > 0.1:
        A(f"  * Test mAP is {gap:.2f} below best val mAP — possible slight overfit or a")
        A("    val/test difficulty mismatch; more data or stronger aug would help.")
    A("")
    A("  Highest-leverage next steps are usually: (a) add more POSITIVE frames,")
    A("  (b) fix label gaps on missed plants, (c) add hard-negative backgrounds for")
    A("  false alarms, (d) try --model yolo11m.pt or SAHI tiled inference for small plants.")
    A("")
    A("=" * 70)
    Path(path).write_text("\n".join(L))
    print(f"\nWrote {path}")
    print("\n".join(L))  # echo the full report to the terminal too
    return f1


# ----------------------------------- main ----------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data.yaml")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=-1, help="-1 = auto (~60% VRAM)")
    ap.add_argument("--name", default="mesquite_yolo11s")
    ap.add_argument("--conf", type=float, default=0.25, help="conf for the per-image report")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr0", type=float, default=None,
                    help="explicit initial LR (AdamW); default lets Ultralytics auto-pick")
    ap.add_argument("--no-amp", action="store_true",
                    help="disable mixed precision (use if AMP training diverges)")
    ap.add_argument("--export-onnx", action="store_true")
    args = ap.parse_args()

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: no CUDA GPU detected — training will be very slow.")

    data_yaml = fix_yaml_path(Path(args.data))
    data_dir = data_yaml.parent
    ds = dataset_stats(data_dir)

    model = YOLO(args.model)
    # live plot after every epoch
    model.add_callback("on_fit_epoch_end", lambda tr: plot_progress(tr.save_dir))

    extra = {"optimizer": "AdamW", "lr0": args.lr0} if args.lr0 else {}
    results = model.train(
        data=str(data_yaml), epochs=args.epochs, patience=args.patience,
        imgsz=args.imgsz, batch=args.batch, project="runs", name=args.name,
        seed=args.seed, amp=not args.no_amp, **extra,
        fliplr=0.5, flipud=0.5, degrees=10.0, scale=0.5,
        mosaic=1.0, close_mosaic=15, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
    )
    save_dir = Path(results.save_dir)
    best = save_dir / "weights" / "best.pt"
    print(f"\nBest weights: {best}")

    # dig best epoch / final losses out of results.csv
    best_epoch, best_val_map, final_losses = "?", 0.0, {}
    csv = save_dir / "results.csv"
    if csv.exists():
        df = pd.read_csv(csv); df.columns = [c.strip() for c in df.columns]
        mcol = next((c for c in df.columns if "mAP50-95(B)" in c), None)
        if mcol:
            i = df[mcol].idxmax()
            best_epoch = int(df["epoch"].iloc[i]); best_val_map = float(df[mcol].iloc[i])
        last = df.iloc[-1]
        final_losses = {c: round(float(last[c]), 4) for c in df.columns
                        if any(k in c for k in ["train/box_loss", "train/cls_loss",
                                                "val/box_loss", "val/cls_loss"])}
    epochs_run = int(df["epoch"].iloc[-1]) if csv.exists() else args.epochs
    early_stopped = epochs_run < args.epochs

    # test-set evaluation
    print("\n=== TEST-SET EVALUATION ===")
    best_model = YOLO(str(best))
    metrics = best_model.val(data=str(data_yaml), split="test", imgsz=args.imgsz, conf=args.conf)

    # confusion-matrix TP/FP/FN (nc=1 -> 2x2, index 0=Mesquite, 1=background)
    try:
        m = metrics.confusion_matrix.matrix
        tp, fp, fn = int(m[0, 0]), int(m[0, 1]), int(m[1, 0])
    except Exception:
        tp = fp = fn = 0

    rows = per_image_counts(best_model, data_dir, args.imgsz, conf=args.conf)

    cfg = dict(model=args.model, imgsz=args.imgsz, epochs_ceiling=args.epochs,
               patience=args.patience, batch=args.batch,
               augmentation="fliplr+flipud+rot10+scale0.5+mosaic+hsv")
    write_summary(save_dir / "RESULTS_SUMMARY.txt", cfg=cfg, ds=ds,
                  best_epoch=best_epoch, best_val_map=best_val_map,
                  final_losses=final_losses, early_stopped=early_stopped,
                  epochs_run=epochs_run, metrics=metrics, cm_counts=(tp, fp, fn),
                  rows=rows, conf=args.conf)

    if args.export_onnx:
        best_model.export(format="onnx", imgsz=args.imgsz)

    print(f"\nDONE.")
    print(f"  Model    : {best}")
    print(f"  Live plot: {save_dir/'progress.png'}")
    print(f"  Report   : {save_dir/'RESULTS_SUMMARY.txt'}  <- send this back to improve results")


if __name__ == "__main__":
    main()
