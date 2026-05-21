"""App-level tiling orchestration (cache paths, preview, train_config helpers)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np

from tiling import TilingConfig, tile_dataset
from tiling.dataset import TilingCancelled
from tiling.cache import load_cached_manifest, tiled_cache_is_valid
from tiling.labels import parse_yolo_label_file, yolo_to_pixel
from tiling.tiler import generate_tiles, tile_filename

CACHE_DIR_NAME = ".cache_tiled"
DEFAULT_TILING_SEED = 42


def cache_path_for_dataset(dataset_root: Path) -> Path:
    return Path(dataset_root).resolve() / CACHE_DIR_NAME


def build_tiled_cache(
    dataset_root: str | Path,
    config: Optional[TilingConfig] = None,
    log_fn: Optional[Callable[[str], None]] = None,
    *,
    force_rebuild: bool = False,
    seed: int = DEFAULT_TILING_SEED,
    progress_fn: Optional[Callable[[str, int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Tuple[bool, str, Optional[Dict]]:
    """
    Build or reuse tiled dataset under datasets/<name>/.cache_tiled/.

    The cache is persistent (not deleted after training). Re-tiling is skipped when
    the source dataset fingerprint and tiling config match manifest.json.
    """
    dataset_root = Path(dataset_root)
    config = config or TilingConfig()
    cache_root = cache_path_for_dataset(dataset_root)

    if not force_rebuild:
        valid, reason = tiled_cache_is_valid(
            cache_root, dataset_root, config, seed=seed
        )
        if valid:
            manifest = load_cached_manifest(cache_root)
            if log_fn:
                summary = manifest.get("summary", {})
                log_fn(
                    "Using existing tiled cache (source dataset and tiling settings unchanged)"
                )
                log_fn(
                    f"  {summary.get('total_tiles', '?')} tiles from "
                    f"{summary.get('source_images', '?')} source images"
                )
            return True, str(cache_root), manifest

        if log_fn and cache_root.is_dir():
            log_fn(f"Rebuilding tiled cache: {reason}")

    try:
        manifest = tile_dataset(
            dataset_root,
            cache_root,
            config=config,
            log_fn=log_fn,
            seed=seed,
            progress_fn=progress_fn,
            cancel_check=cancel_check,
        )
        return True, str(cache_root), manifest
    except TilingCancelled as exc:
        return False, str(exc), None
    except Exception as exc:
        return False, str(exc), None


def _train_config_paths(model_path: str | Path) -> list[Path]:
    mp = Path(model_path).resolve()
    candidates = [mp.parent / "train_config.json"]
    if mp.parent.name == "weights":
        candidates.append(mp.parent.parent / "train_config.json")
    return candidates


def load_train_config(model_path: str | Path) -> Optional[Dict]:
    """Read models/<run>/train_config.json if present."""
    for cfg_path in _train_config_paths(model_path):
        if not cfg_path.exists():
            continue
        try:
            return json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
    return None


def load_train_tiling_config(model_path: str | Path) -> Optional[TilingConfig]:
    """Read tiling settings from models/<run>/train_config.json if present."""
    data = load_train_config(model_path)
    if not data:
        return None
    tiling = data.get("tiling") or {}
    if tiling.get("enabled"):
        return TilingConfig.from_dict(tiling)
    return None


def load_train_img_size(model_path: str | Path, default: int = 640) -> int:
    """YOLO imgsz from train_config.json (separate from tile_size)."""
    data = load_train_config(model_path)
    if not data:
        return default
    return int(data.get("img_size", default))


def preview_tiling(
    dataset_root: str | Path,
    image_stem: Optional[str] = None,
    config: Optional[TilingConfig] = None,
    max_sample_tiles: int = 5,
) -> Tuple[bool, Dict]:
    """
    Run tiler on one source image for validation UI.
    Returns grid overlay base64 and sample tile previews.
    """
    import base64

    config = config or TilingConfig()
    root = Path(dataset_root).resolve()
    train_images = root / "train" / "images"
    if not train_images.exists():
        return False, {"error": "train/images not found"}

    images = sorted(
        p for p in train_images.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    if not images:
        return False, {"error": "No images in train/images"}

    if image_stem:
        matches = [p for p in images if p.stem == image_stem]
        image_path = matches[0] if matches else images[0]
    else:
        image_path = images[0]

    image = cv2.imread(str(image_path))
    if image is None:
        return False, {"error": f"Could not read {image_path.name}"}

    h, w = image.shape[:2]
    labels_path = root / "train" / "labels" / f"{image_path.stem}.txt"
    overlay = image.copy()
    for box in parse_yolo_label_file(labels_path, w, h):
        pb = yolo_to_pixel(box, w, h)
        cv2.rectangle(
            overlay,
            (int(pb.x1), int(pb.y1)),
            (int(pb.x2), int(pb.y2)),
            (0, 255, 0),
            2,
        )

    windows = generate_tiles(image, config)
    for win in windows:
        cv2.rectangle(overlay, (win.x0, win.y0), (win.x1, win.y1), (255, 180, 0), 1)

    ok, buf = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return False, {"error": "Could not encode preview"}
    grid_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    sample_tiles = []
    for win in windows[:max_sample_tiles]:
        tile = image[win.y0 : win.y1, win.x0 : win.x1]
        for box in parse_yolo_label_file(labels_path, w, h):
            from tiling.labels import remap_box_to_tile

            pb = yolo_to_pixel(box, w, h)
            yb = remap_box_to_tile(
                pb, win.x0, win.y0, win.x1, win.y1, config.tile_size, config.min_box_visibility
            )
            if yb is None:
                continue
            pb2 = yolo_to_pixel(yb, config.tile_size, config.tile_size)
            cv2.rectangle(
                tile,
                (int(pb2.x1), int(pb2.y1)),
                (int(pb2.x2), int(pb2.y2)),
                (0, 255, 0),
                0,
            )
        tok, tbuf = cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if tok:
            sample_tiles.append({
                "name": tile_filename(image_path.stem, win.row, win.col, image_path.suffix),
                "image_base64": base64.b64encode(tbuf.tobytes()).decode("ascii"),
                "roi_overlap": round(win.roi_overlap_ratio, 3),
            })

    return True, {
        "source_image": image_path.name,
        "dimensions": f"{w}x{h}",
        "tile_count": len(windows),
        "grid_overlay_base64": grid_b64,
        "sample_tiles": sample_tiles,
        "config": config.to_dict(),
    }
