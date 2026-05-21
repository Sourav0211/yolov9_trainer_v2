"""Tiled dataset cache validity (skip re-tiling when source + config unchanged)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Tuple

from tiling.config import TilingConfig

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "val")
SUBDIRS = ("images", "labels")


def compute_dataset_fingerprint(dataset_root: Path) -> str:
    """
    Fingerprint of source train/val images, labels, and data.yaml.
    Uses path + mtime + size so edits and re-uploads invalidate the cache.
    """
    dataset_root = Path(dataset_root).resolve()
    parts: list[str] = []

    for split in SPLITS:
        for sub in SUBDIRS:
            directory = dataset_root / split / sub
            if not directory.is_dir():
                continue
            for path in sorted(directory.iterdir()):
                if not path.is_file():
                    continue
                if sub == "images" and path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                if sub == "labels" and path.suffix.lower() != ".txt":
                    continue
                stat = path.stat()
                rel = path.relative_to(dataset_root).as_posix()
                parts.append(f"{rel}:{stat.st_mtime_ns}:{stat.st_size}")

    data_yaml = dataset_root / "data.yaml"
    if data_yaml.is_file():
        stat = data_yaml.stat()
        parts.append(f"data.yaml:{stat.st_mtime_ns}:{stat.st_size}")

    payload = "\n".join(parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def tiled_cache_is_valid(
    cache_root: Path,
    dataset_root: Path,
    config: TilingConfig,
    *,
    seed: int = 42,
) -> Tuple[bool, str]:
    """
    Return (True, reason) if an existing .cache_tiled can be reused as-is.
    """
    cache_root = Path(cache_root).resolve()
    dataset_root = Path(dataset_root).resolve()

    if not cache_root.is_dir():
        return False, "cache directory missing"

    if not (cache_root / "data.yaml").is_file():
        return False, "cached data.yaml missing"

    for split in SPLITS:
        if (dataset_root / split / "images").is_dir():
            if not (cache_root / split / "images").is_dir():
                return False, f"cached {split}/images missing"

    manifest_path = cache_root / "manifest.json"
    if not manifest_path.is_file():
        return False, "manifest.json missing"

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, "manifest.json unreadable"

    if Path(manifest.get("source_dataset", "")).resolve() != dataset_root:
        return False, "cache was built for a different dataset path"

    current_fp = compute_dataset_fingerprint(dataset_root)
    if manifest.get("source_fingerprint") != current_fp:
        return False, "source dataset changed since last tiling"

    if manifest.get("tiling") != config.to_dict():
        return False, "tiling settings changed"

    if manifest.get("seed", 42) != seed:
        return False, "tiling random seed changed (negative tile sample)"

    return True, "cache is up to date"


def load_cached_manifest(cache_root: Path) -> Dict:
    manifest_path = Path(cache_root) / "manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)
