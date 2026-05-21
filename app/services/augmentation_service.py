"""Augmentation hyperparameters for fine-defect / tiled YOLO training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

BASE_HYP = Path(__file__).resolve().parent.parent.parent / 'data' / 'hyps' / 'hyp.fine-defect.yaml'

# YOLOv9 uses --close-mosaic CLI (not hyp yaml); keep 20 if mosaic is ever re-enabled.
CLOSE_MOSAIC_EPOCHS = 20

TRAIN_BATCH_GLOB = 'train_batch*.jpg'


def default_augmentation_options() -> dict[str, Any]:
    """Defaults for symmetric inspection parts (see docs/yolo_augmentation_prompt.md)."""
    return {
        'part_rotationally_symmetric': True,
        'part_vertically_symmetric': True,
    }


def resolve_augmentation_values(options: dict[str, Any] | None) -> dict[str, float]:
    opts = {**default_augmentation_options(), **(options or {})}
    degrees = 180.0 if opts.get('part_rotationally_symmetric', True) else 0.0
    flipud = 0.5 if opts.get('part_vertically_symmetric', True) else 0.0
    return {'degrees': degrees, 'flipud': flipud}


def prepare_run_hyp(
    models_folder: Path,
    model_name: str,
    augmentation: dict[str, Any] | None = None,
) -> Path | None:
    """
    Write a per-run hyp file with part-specific degrees/flipud.

    Returns None if the base fine-defect hyp is missing.
    """
    if not BASE_HYP.is_file():
        return None

    with open(BASE_HYP, 'r', encoding='utf-8') as f:
        hyp = yaml.safe_load(f) or {}

    aug_vals = resolve_augmentation_values(augmentation)
    hyp['degrees'] = aug_vals['degrees']
    hyp['flipud'] = aug_vals['flipud']

    run_dir = Path(models_folder) / model_name
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / 'hyp.run.yaml'
    with open(out_path, 'w', encoding='utf-8') as f:
        yaml.dump(hyp, f, default_flow_style=False, sort_keys=False)
    return out_path


def find_train_batch_samples(run_dir: Path) -> list[Path]:
    if not run_dir.is_dir():
        return []
    return sorted(run_dir.glob(TRAIN_BATCH_GLOB))
