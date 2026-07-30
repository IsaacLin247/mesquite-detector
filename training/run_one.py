#!/usr/bin/env python3
"""Run ONE experiment from a JSON config, then evaluate on the test split.

Usage: python run_one.py <cfg.json>
cfg = {"name": ..., "model": "yolo11m.pt", "data": "data/data.yaml",
       "imgsz": 1024, "epochs": 300, "patience": 30, "batch": 16,
       "overrides": {...}}   # extra kwargs passed straight to model.train()

Writes <project>/<name>/metrics.json on success.
"""
import json
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

PROJECT = "runs"


def fix_yaml(data_yaml: Path) -> Path:
    data_yaml = data_yaml.resolve()
    cfg = yaml.safe_load(data_yaml.read_text())
    cfg["path"] = str(data_yaml.parent)
    data_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return data_yaml


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    data_yaml = fix_yaml(Path(cfg["data"]))

    model = YOLO(cfg["model"])
    model.train(
        data=str(data_yaml),
        epochs=cfg["epochs"],
        patience=cfg["patience"],
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        project=PROJECT,
        name=cfg["name"],
        exist_ok=True,
        seed=0,
        fliplr=0.5, flipud=0.5, degrees=10.0, scale=0.5,
        mosaic=1.0, close_mosaic=15, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
        **cfg.get("overrides", {}),
    )

    run_dir = Path(PROJECT) / cfg["name"]
    best = run_dir / "weights" / "best.pt"
    m = YOLO(str(best)).val(data=str(data_yaml), split="test", imgsz=cfg["imgsz"])
    (run_dir / "metrics.json").write_text(json.dumps({
        "test_map50_95": round(m.box.map, 4),
        "test_map50": round(m.box.map50, 4),
        "test_precision": round(m.box.mp, 4),
        "test_recall": round(m.box.mr, 4),
    }))
    print("EXPERIMENT_COMPLETE", cfg["name"])


if __name__ == "__main__":
    main()
