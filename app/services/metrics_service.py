from __future__ import annotations

import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _safe_resolve_under(parent: Path, child: Path) -> Path | None:
    try:
        p = child.resolve()
        parent_r = parent.resolve()
        p.relative_to(parent_r)
        return p
    except (ValueError, OSError):
        return None


def parse_results_csv(run_dir: Path) -> dict | None:
    """Summarize training results.csv (per-epoch validation metrics)."""
    csv_path = run_dir / "results.csv"
    if not csv_path.is_file():
        return None
    rows = []
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, skipinitialspace=True)
            if not reader.fieldnames:
                return None
            for raw in reader:
                row = {((k or "").strip()): (v.strip() if isinstance(v, str) else v) for k, v in raw.items()}
                rows.append(row)
    except OSError:
        return None
    if not rows:
        return None

    def _float(row, key, default=0.0):
        try:
            return float(row.get(key, default))
        except (TypeError, ValueError):
            return default

    summaries = []
    map_key = "metrics/mAP_0.5:0.95"
    for row in rows:
        try:
            epoch = int(float(row.get("epoch", 0)))
        except (TypeError, ValueError):
            epoch = len(summaries)
        summaries.append(
            {
                "epoch": epoch,
                "precision": _float(row, "metrics/precision"),
                "recall": _float(row, "metrics/recall"),
                "mAP50": _float(row, "metrics/mAP_0.5"),
                "mAP50_95": _float(row, map_key),
            }
        )

    last = summaries[-1]
    best = max(summaries, key=lambda s: s["mAP50_95"])
    return {
        "epochs_logged": len(summaries),
        "last": last,
        "best": best,
    }


def read_cached_validation(run_dir: Path) -> dict | None:
    p = run_dir / "validation_metrics.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def run_validation(
    *,
    run_dir: Path,
    yolov9_folder: Path,
    weights: Path,
    data_yaml: Path,
    device: str,
    batch_size: int,
    imgsz: int,
) -> tuple[bool, dict]:
    """
    Run yolov9 val via worker subprocess; write validation_metrics.json on success.
    """
    if not yolov9_folder.is_dir():
        return False, {"error": "YOLOv9 repository not found. Train once or clone yolov9."}
    if not weights.is_file():
        return False, {"error": f"Weights not found: {weights}"}
    if not data_yaml.is_file():
        return False, {"error": f"data.yaml not found: {data_yaml}"}

    worker = Path(__file__).resolve().parent.parent / "yolov9_val_worker.py"
    if not worker.is_file():
        return False, {"error": "Internal worker script missing (yolov9_val_worker.py)"}

    out_json = run_dir / "_val_metrics_out.json"
    project = run_dir
    name = "_ui_val"

    cmd = [
        sys.executable,
        str(worker),
        str(yolov9_folder.resolve()),
        str(data_yaml.resolve()),
        str(weights.resolve()),
        device,
        str(batch_size),
        str(imgsz),
        str(project.resolve()),
        name,
        str(out_json.resolve()),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=7200,
            cwd=str(yolov9_folder.parent),
        )
    except subprocess.TimeoutExpired:
        return False, {"error": "Validation timed out."}
    except OSError as e:
        return False, {"error": f"Failed to spawn validation: {e}"}

    payload: dict = {"error": "Validation produced no output"}
    try:
        if out_json.is_file():
            payload = json.loads(out_json.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        payload = {"error": "Invalid JSON from validation worker", "stderr": proc.stderr[:2000]}
    finally:
        try:
            out_json.unlink(missing_ok=True)
        except OSError:
            pass

    if proc.returncode != 0 and "error" not in payload:
        err = (proc.stderr or proc.stdout or "").strip()
        payload = {"error": err or f"val exit {proc.returncode}"}

    if "error" in payload:
        return False, payload

    cache = {
        "computed_at": datetime.now(timezone.utc).isoformat(),
        "weights": str(weights),
        "data_yaml": str(data_yaml),
        "device": device,
        "batch_size": batch_size,
        "imgsz": imgsz,
        **payload,
    }
    try:
        (run_dir / "validation_metrics.json").write_text(json.dumps(cache, indent=2), encoding="utf-8")
    except OSError as e:
        return True, {**cache, "warning": f"Could not save cache file: {e}"}

    return True, cache


def resolve_run_directory(models_folder: Path, run_name: str) -> Path | None:
    if not run_name or ".." in run_name or "/" in run_name or "\\" in run_name:
        return None
    run_dir = models_folder / run_name
    if _safe_resolve_under(models_folder, run_dir) is None:
        return None
    return run_dir if run_dir.is_dir() else None


def get_run_config(run_dir: Path) -> dict:
    p = run_dir / "train_config.json"
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def get_metrics_payload(
    *,
    run_dir: Path,
    models_folder: Path,
    yolov9_folder: Path,
) -> dict:
    training = parse_results_csv(run_dir)
    cached = read_cached_validation(run_dir)
    cfg = get_run_config(run_dir)
    hyp = (cfg.get("hyperparameters") or {}) if isinstance(cfg, dict) else {}

    best_w = run_dir / "weights" / "best.pt"
    dataset_path = cfg.get("dataset_path") if isinstance(cfg, dict) else None
    data_yaml = Path(dataset_path) / "data.yaml" if dataset_path else None
    data_ok = bool(data_yaml and data_yaml.is_file())

    return {
        "run_name": run_dir.name,
        "training_csv": training,
        "validation": cached,
        "can_validate": bool(best_w.is_file() and data_ok),
        "validate_options": {
            "weights": str(best_w) if best_w.is_file() else None,
            "data_yaml": str(data_yaml) if data_ok else None,
            "device": hyp.get("device") or ("0" if _cuda_available() else "cpu"),
            "batch_size": int(hyp.get("batch_size") or 16),
            "imgsz": int(hyp.get("img_size") or 640),
        },
    }


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False
