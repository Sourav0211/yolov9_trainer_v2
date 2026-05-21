"""Stage A: tile YOLO training/val datasets."""

from __future__ import annotations

import json
import random
import shutil
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

class TilingCancelled(Exception):
    """Raised when the user stops training during dataset tiling."""

import cv2
import numpy as np
import yaml

from tiling.config import TilingConfig
from tiling.labels import (
    YoloBox,
    format_yolo_line,
    parse_yolo_label_file,
    remap_box_to_tile,
    yolo_to_pixel,
)
from tiling.cache import compute_dataset_fingerprint
from tiling.tiler import compute_tile_grid, generate_tiles, image_needs_tiling, tile_filename

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _list_images(images_dir: Path) -> List[Path]:
    if not images_dir.exists():
        return []
    return sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _class_counts_from_label_dir(labels_dir: Path) -> Counter:
    counts: Counter = Counter()
    if not labels_dir.exists():
        return counts
    for lp in labels_dir.glob("*.txt"):
        for box in parse_yolo_label_file(lp, 1, 1):
            counts[box.cls] += 1
    return counts


def _write_label_file(path: Path, boxes: List[YoloBox]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if boxes:
        path.write_text("\n".join(format_yolo_line(b) for b in boxes) + "\n", encoding="utf-8")
    else:
        path.write_text("", encoding="utf-8")


def _write_tile_record(
    record: dict,
    images_dir: Path,
    labels_dir: Path,
) -> None:
    out_img = images_dir / record["out_name"]
    out_lbl = labels_dir / f"{record['label_stem']}.txt"
    cv2.imwrite(str(out_img), record["tile"])
    _write_label_file(out_lbl, record.get("boxes") or [])


def _iter_image_tile_records(
    image_path: Path,
    labels_dir: Path,
    config: TilingConfig,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Iterator[dict]:
    """Yield tile records one at a time (tile array freed after each write)."""
    t0 = time.perf_counter()
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    h, w = image.shape[:2]
    stem = image_path.stem
    ext = image_path.suffix.lower() or ".jpg"
    label_path = labels_dir / f"{stem}.txt"

    if log_fn:
        log_fn(f"  size {w}×{h}px, loading labels...")

    src_boxes = parse_yolo_label_file(label_path, w, h)
    pixel_boxes = [yolo_to_pixel(b, w, h) for b in src_boxes]

    if not image_needs_tiling(w, h, config):
        record = {
            "out_name": image_path.name,
            "label_stem": stem,
            "tile": image,
            "boxes": src_boxes,
            "is_positive": bool(src_boxes),
        }
        yield record
        if log_fn:
            log_fn(f"  1 tile (no grid) in {time.perf_counter() - t0:.1f}s")
        return

    raw_grid = len(compute_tile_grid(w, h, config))
    windows = generate_tiles(image, config)
    n_win = len(windows)
    if log_fn:
        log_fn(
            f"  {n_win} tile windows ({raw_grid} grid positions, "
            f"{w}×{h}px, stride={config.stride})..."
        )

    for tidx, win in enumerate(windows, start=1):
        if log_fn and n_win > 80 and tidx % 50 == 0:
            log_fn(f"  tile {tidx}/{n_win}...")
        remapped: List[YoloBox] = []
        for pbox in pixel_boxes:
            ybox = remap_box_to_tile(
                pbox,
                win.x0,
                win.y0,
                win.x1,
                win.y1,
                config.tile_size,
                config.min_box_visibility,
            )
            if ybox is not None:
                remapped.append(ybox)

        out_name = tile_filename(stem, win.row, win.col, ext)
        base = {
            "out_name": out_name,
            "label_stem": Path(out_name).stem,
            "source_image": str(image_path),
            "x0": win.x0,
            "y0": win.y0,
            "x1": win.x1,
            "y1": win.y1,
            "row": win.row,
            "col": win.col,
            "boxes": remapped,
            "is_positive": bool(remapped),
        }
        if remapped:
            base["tile"] = image[win.y0 : win.y1, win.x0 : win.x1]
        yield base

    if log_fn:
        log_fn(f"  finished {n_win} tiles in {time.perf_counter() - t0:.1f}s")


def _write_negative_from_meta(
    meta: dict,
    images_dir: Path,
    labels_dir: Path,
    config: TilingConfig,
) -> None:
    image = cv2.imread(meta["source_image"])
    if image is None:
        return
    tile = image[meta["y0"] : meta["y1"], meta["x0"] : meta["x1"]]
    _write_tile_record(
        {
            "out_name": meta["out_name"],
            "label_stem": meta["label_stem"],
            "tile": tile,
            "boxes": [],
        },
        images_dir,
        labels_dir,
    )


def _subsample_negatives(
    negatives: List[dict],
    positive_count: int,
    ratio: int,
    rng: random.Random,
) -> List[dict]:
    if positive_count == 0:
        return negatives
    max_neg = positive_count * ratio
    if len(negatives) <= max_neg:
        return negatives
    return rng.sample(negatives, max_neg)


def _tile_split(
    split: str,
    dataset_root: Path,
    cache_root: Path,
    config: TilingConfig,
    log_fn: Optional[Callable[[str], None]],
    rng: random.Random,
    *,
    progress_fn: Optional[Callable[[str, int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict:
    images_dir = dataset_root / split / "images"
    labels_dir = dataset_root / split / "labels"
    out_images = cache_root / split / "images"
    out_labels = cache_root / split / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    images = _list_images(images_dir)
    total = len(images)
    if log_fn:
        log_fn(f"Tiling {split}: {total} source images...")
    positive_count = 0
    negative_meta: List[dict] = []
    counts_before: Counter = Counter()
    counts_after: Counter = Counter()

    for idx, image_path in enumerate(images, start=1):
        if cancel_check and cancel_check():
            raise TilingCancelled(f"Tiling cancelled during {split}")
        if progress_fn:
            progress_fn(split, idx, total, image_path.name)
        if log_fn:
            log_fn(f"Tiling {split}: {idx}/{total} — {image_path.name}")

        label_path = labels_dir / f"{image_path.stem}.txt"
        for box in parse_yolo_label_file(label_path, 1, 1):
            counts_before[box.cls] += 1

        img_pos = 0
        img_neg = 0
        for record in _iter_image_tile_records(
            image_path, labels_dir, config, log_fn=log_fn
        ):
            if cancel_check and cancel_check():
                raise TilingCancelled(f"Tiling cancelled during {split}")
            if record["is_positive"]:
                _write_tile_record(record, out_images, out_labels)
                positive_count += 1
                img_pos += 1
                for box in record.get("boxes") or []:
                    counts_after[box.cls] += 1
            else:
                img_neg += 1
                negative_meta.append({
                    "out_name": record["out_name"],
                    "label_stem": record["label_stem"],
                    "source_image": record["source_image"],
                    "x0": record["x0"],
                    "y0": record["y0"],
                    "x1": record["x1"],
                    "y1": record["y1"],
                })

        if log_fn:
            log_fn(
                f"  → {img_pos} positive saved, {img_neg} empty windows "
                f"(negatives subsampled later)"
            )

    kept_negative = _subsample_negatives(
        negative_meta,
        positive_count,
        config.neg_to_pos_ratio,
        rng,
    )
    if log_fn:
        log_fn(
            f"Writing {len(kept_negative)}/{len(negative_meta)} subsampled negative "
            f"tiles for {split}..."
        )

    for widx, record in enumerate(kept_negative, start=1):
        if cancel_check and cancel_check():
            raise TilingCancelled(f"Tiling cancelled while writing {split} negatives")
        if log_fn and widx % 200 == 0:
            log_fn(f"  negative tile {widx}/{len(kept_negative)}...")
        _write_negative_from_meta(record, out_images, out_labels, config)

    if log_fn:
        log_fn(f"Finished {split} split.")

    return {
        "split": split,
        "source_images": len(images),
        "positive_tiles": positive_count,
        "negative_candidates": len(negative_meta),
        "negative_tiles_kept": len(kept_negative),
        "total_tiles": positive_count + len(kept_negative),
        "class_counts_before": dict(counts_before),
        "class_counts_after": dict(counts_after),
    }


def tile_dataset(
    dataset_root: Path,
    cache_root: Path,
    config: Optional[TilingConfig] = None,
    *,
    seed: int = 42,
    log_fn: Optional[Callable[[str], None]] = None,
    progress_fn: Optional[Callable[[str, int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict:
    """
    Tile train/val splits into cache_root without modifying dataset_root.
    Writes data.yaml and manifest.json under cache_root.
    """
    dataset_root = Path(dataset_root).resolve()
    cache_root = Path(cache_root).resolve()
    config = config or TilingConfig()
    rng = random.Random(seed)

    if cache_root.exists():
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    data_yaml_src = dataset_root / "data.yaml"
    if not data_yaml_src.exists():
        raise FileNotFoundError(f"data.yaml not found in {dataset_root}")

    with open(data_yaml_src, "r") as f:
        data_cfg = yaml.safe_load(f) or {}

    split_stats = []
    for split in ("train", "val"):
        if (dataset_root / split / "images").exists():
            split_stats.append(
                _tile_split(
                    split,
                    dataset_root,
                    cache_root,
                    config,
                    log_fn,
                    rng,
                    progress_fn=progress_fn,
                    cancel_check=cancel_check,
                )
            )

    data_cfg["path"] = str(cache_root)
    for key in ("train", "val", "test"):
        if data_cfg.get(key):
            rel = Path(str(data_cfg[key]))
            if rel.parts and rel.parts[0] in ("train", "val", "test"):
                data_cfg[key] = str(rel)
            else:
                data_cfg[key] = f"{rel.parts[0]}/images" if rel.parts else key

    if not data_cfg.get("train"):
        data_cfg["train"] = "train/images"
    if not data_cfg.get("val"):
        data_cfg["val"] = "val/images"

    with open(cache_root / "data.yaml", "w") as f:
        yaml.dump(data_cfg, f, default_flow_style=False, sort_keys=False)

    total_source = sum(s["source_images"] for s in split_stats)
    total_tiles = sum(s["total_tiles"] for s in split_stats)
    total_pos = sum(s["positive_tiles"] for s in split_stats)
    total_neg = sum(s["negative_tiles_kept"] for s in split_stats)

    manifest = {
        "version": 1,
        "source_dataset": str(dataset_root),
        "source_fingerprint": compute_dataset_fingerprint(dataset_root),
        "seed": seed,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tiling": config.to_dict(),
        "stride": config.stride,
        "splits": split_stats,
        "summary": {
            "source_images": total_source,
            "total_tiles": total_tiles,
            "positive_tiles": total_pos,
            "negative_tiles_kept": total_neg,
            "avg_tiles_per_image": round(total_tiles / total_source, 2) if total_source else 0,
        },
    }
    with open(cache_root / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    if log_fn:
        log_fn(
            f"Tiling complete: {total_source} source images → {total_tiles} tiles "
            f"({total_pos} positive, {total_neg} negative kept)"
        )
        if total_source:
            log_fn(f"Average tiles per image: {manifest['summary']['avg_tiles_per_image']}")
        log_fn(f"Tiled dataset path: {cache_root}")

    return manifest
