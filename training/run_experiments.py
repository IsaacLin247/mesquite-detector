#!/usr/bin/env python3
"""Experiment queue for the mesquite detector.

Runs experiments sequentially, health-gates each one (kills diverged runs early
instead of wasting the night), evaluates every survivor on the test split, and
keeps a running summary.csv + EXPERIMENT_REPORT.md.

Self-sufficient: keeps going even if the supervising session disappears.
"""
import csv
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

BASE = Path("experiments")
RUNS = BASE / "runs"
BASE.mkdir(exist_ok=True)
RUNS.mkdir(exist_ok=True)

DATA = "data/data.yaml"
TILED_DATA = "data_tiled/data.yaml"

# Divergence rules (tuned to NOT kill rocky-warmup runs that recover, like the
# pinned 8.3.204 run did: inf/nan epochs 1-6, healthy from 7).
MIN_EPOCHS_BEFORE_JUDGING = 15
WALL_CAP_MIN = 100

EXPERIMENTS = [
    # (name, cfg) — ordered by information value
    ("probe_s20",    dict(model="yolo11s.pt",  data=DATA, imgsz=1024, epochs=20,  patience=20, batch=16)),
    ("L_1024",       dict(model="yolo11l.pt",  data=DATA, imgsz=1024, epochs=300, patience=30, batch=16)),
    ("M_1536",       dict(model="yolo11m.pt",  data=DATA, imgsz=1536, epochs=200, patience=30, batch=8)),
    ("M_nomosaic",   dict(model="yolo11m.pt",  data=DATA, imgsz=1024, epochs=300, patience=30, batch=16,
                          overrides=dict(mosaic=0.0))),
    ("TILED_M",      dict(model="yolo11m.pt",  data=TILED_DATA, imgsz=1024, epochs=300, patience=30, batch=16)),
    ("RTDETR_L",     dict(model="rtdetr-l.pt", data=DATA, imgsz=1024, epochs=200, patience=30, batch=8)),
    ("M_coslr_mixup",dict(model="yolo11m.pt",  data=DATA, imgsz=1024, epochs=300, patience=30, batch=16,
                          overrides=dict(cos_lr=True, mixup=0.1))),
    ("S_full",       dict(model="yolo11s.pt",  data=DATA, imgsz=1024, epochs=300, patience=30, batch=16)),
    ("X_1024",       dict(model="yolo11x.pt",  data=DATA, imgsz=1024, epochs=200, patience=30, batch=8)),
]

SUMMARY = BASE / "summary.csv"
REPORT = BASE / "EXPERIMENT_REPORT.md"


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(BASE / "orchestrator.log", "a") as f:
        f.write(line + "\n")


def read_val_cls(run_dir):
    """Return list of val/cls_loss strings from results.csv (may be 'nan')."""
    csvf = run_dir / "results.csv"
    if not csvf.exists():
        return []
    try:
        rows = list(csv.DictReader(open(csvf)))
    except Exception:
        return []
    key = next((k for k in (rows[0].keys() if rows else []) if "val/cls_loss" in k), None)
    return [r[key].strip() for r in rows if key and r.get(key)] if key else []


def is_diverged(vals):
    if len(vals) < MIN_EPOCHS_BEFORE_JUDGING:
        return False
    last3 = vals[-3:]
    def bad(v):
        if v in ("nan", "inf", ""):
            return True
        try:
            return float(v) > 100
        except ValueError:
            return True
    if all(bad(v) for v in last3):
        return True
    if len(vals) >= 18 and len(set(vals[-4:])) == 1:   # frozen EMA signature
        return True
    return False


def run_experiment(name, cfg):
    cfg = dict(cfg, name=name)
    cfg_path = BASE / f"{name}.json"
    cfg_path.write_text(json.dumps(cfg))
    run_dir = RUNS / name
    log(f"START {name}: {cfg['model']} imgsz={cfg['imgsz']} epochs={cfg['epochs']}")

    t0 = time.time()
    proc = subprocess.Popen(
        [sys.executable, str(BASE / "run_one.py"), str(cfg_path)],
        stdout=open(BASE / f"{name}.log", "w"), stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    status = "COMPLETED"
    while proc.poll() is None:
        time.sleep(60)
        mins = (time.time() - t0) / 60
        vals = read_val_cls(run_dir)
        if is_diverged(vals):
            log(f"KILL {name}: diverged (last val_cls: {vals[-3:]})")
            status = "DIVERGED"
            proc.send_signal(signal.SIGKILL)
            break
        if mins > WALL_CAP_MIN:
            log(f"KILL {name}: wall cap {WALL_CAP_MIN} min")
            status = "TIMECAP"
            proc.send_signal(signal.SIGKILL)
            break
    if proc.poll() is None:
        proc.wait()
    if status == "COMPLETED" and proc.returncode != 0:
        status = "CRASHED"

    mins = round((time.time() - t0) / 60, 1)
    metrics = {}
    mfile = run_dir / "metrics.json"
    if mfile.exists():
        metrics = json.loads(mfile.read_text())
    epochs_run = len(read_val_cls(run_dir))
    row = dict(name=name, status=status, epochs=epochs_run, minutes=mins,
               test_map50=metrics.get("test_map50", ""),
               test_map50_95=metrics.get("test_map50_95", ""),
               test_precision=metrics.get("test_precision", ""),
               test_recall=metrics.get("test_recall", ""))
    new = not SUMMARY.exists()
    with open(SUMMARY, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)
    log(f"END {name}: {status} epochs={epochs_run} {metrics}")
    write_report()
    return status


def write_report():
    lines = ["# Experiment Report", ""]
    if SUMMARY.exists():
        rows = list(csv.DictReader(open(SUMMARY)))
        lines.append("| exp | status | epochs | min | test mAP50 | mAP50-95 | P | R |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for r in rows:
            lines.append(f"| {r['name']} | {r['status']} | {r['epochs']} | {r['minutes']} | "
                         f"{r['test_map50']} | {r['test_map50_95']} | {r['test_precision']} | {r['test_recall']} |")
    REPORT.write_text("\n".join(lines) + "\n")


def main():
    log("=== EXPERIMENT QUEUE STARTING ===")
    # Build tiled dataset before the queue (needed by TILED_M)
    if not Path(TILED_DATA).exists():
        log("building tiled dataset...")
        r = subprocess.run([sys.executable, str(BASE / "tile_dataset.py"),
                            "data", "data_tiled"],
                           capture_output=True, text=True)
        log("tiler: " + (r.stdout or "").strip().replace("\n", " | "))

    # Probe gate: if the stack itself is broken, stop after the probe instead of
    # burning the night on divergence.
    first_status = run_experiment(*EXPERIMENTS[0])
    if first_status in ("DIVERGED", "CRASHED"):
        log("PROBE FAILED — stack unhealthy; aborting queue to save GPU hours.")
        (BASE / "QUEUE_ABORTED").touch()
        return
    for name, cfg in EXPERIMENTS[1:]:
        run_experiment(name, cfg)
    (BASE / "QUEUE_DONE").touch()
    log("=== EXPERIMENT QUEUE DONE ===")


if __name__ == "__main__":
    main()
