#!/usr/bin/env python3
"""
Invoked by metrics_service to run YOLOv9 validation in the repo's yolov9 folder.
Writes a JSON file with mean and per-class mAP@0.5:0.95 (and mean P, R, mAP50).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _ordered_names(data: dict) -> list:
    names = data.get("names") or []
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=lambda x: int(str(x)))]
    if isinstance(names, list):
        return list(names)
    return []


def main() -> int:
    if len(sys.argv) < 10:
        print("usage: yolov9_val_worker.py YOLOV9_ROOT data.yaml weights device batch imgsz project_dir run_name out.json", file=sys.stderr)
        return 2

    yolov9 = Path(sys.argv[1]).resolve()
    data_yaml = str(Path(sys.argv[2]).resolve())
    weights = str(Path(sys.argv[3]).resolve())
    device = sys.argv[4]
    batch_size = int(sys.argv[5])
    imgsz = int(sys.argv[6])
    project = Path(sys.argv[7]).resolve()
    name = sys.argv[8]
    out_path = Path(sys.argv[9]).resolve()

    if not yolov9.is_dir():
        out_path.write_text(json.dumps({"error": f"YOLOv9 folder not found: {yolov9}"}))
        return 1

    os.chdir(yolov9)
    if str(yolov9) not in sys.path:
        sys.path.insert(0, str(yolov9))

    try:
        import yaml
        from val import run
    except ImportError as e:
        out_path.write_text(json.dumps({"error": f"Import failed: {e}"}))
        return 1

    try:
        with open(data_yaml, "r", encoding="utf-8") as f:
            data_dict = yaml.safe_load(f) or {}
    except OSError as e:
        out_path.write_text(json.dumps({"error": f"Cannot read data yaml: {e}"}))
        return 1

    class_names = _ordered_names(data_dict)
    nc = int(data_dict.get("nc") or len(class_names) or 0)

    try:
        result = run(
            data=data_yaml,
            weights=weights,
            batch_size=batch_size,
            imgsz=imgsz,
            device=device,
            workers=min(8, max(1, batch_size)),
            plots=False,
            verbose=False,
            project=project,
            name=name,
            exist_ok=True,
            single_cls=False,
            augment=False,
            conf_thres=0.001,
            iou_thres=0.7,
        )
    except Exception as e:
        out_path.write_text(json.dumps({"error": str(e)}))
        return 1

    tup = result[0]
    mp, mr, map50, map_ = float(tup[0]), float(tup[1]), float(tup[2]), float(tup[3])
    maps = result[1]

    try:
        maps_list = maps.tolist() if hasattr(maps, "tolist") else list(maps)
    except Exception:
        maps_list = [float(x) for x in maps]

    per_class = []
    for i, m in enumerate(maps_list):
        label = class_names[i] if i < len(class_names) else str(i)
        per_class.append({"class": label, "mAP50_95": float(m)})

    out = {
        "mean": {
            "precision": mp,
            "recall": mr,
            "mAP50": map50,
            "mAP50_95": map_,
        },
        "per_class": per_class,
        "num_classes": nc,
    }
    out_path.write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
