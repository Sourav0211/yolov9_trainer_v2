"""Stage B: tile image, run batched detection, merge with class-aware NMS."""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np

from tiling.config import TilingConfig
from tiling.labels import class_aware_nms
from tiling.tiler import TileWindow, generate_tiles, image_needs_tiling


def translate_detections_to_global(
    detections: List[dict],
    x0: int,
    y0: int,
) -> List[dict]:
    """Map tile-local xyxy boxes (0–tile_size) to full-image coordinates via origin offset."""
    global_dets = []
    for det in detections:
        x1, y1, x2, y2 = det["xyxy"]
        global_dets.append({
            **det,
            "xyxy": [x1 + x0, y1 + y0, x2 + x0, y2 + y0],
        })
    return global_dets


def tile_and_predict(
    image_bgr: np.ndarray,
    predict_fn: Callable[[List[np.ndarray]], List[List[dict]]],
    config: Optional[TilingConfig] = None,
    *,
    conf_threshold: float = 0.25,
) -> Tuple[List[dict], List[TileWindow]]:
    """
    predict_fn: receives a batch of native BGR tile crops, returns list of detection lists per tile.
    Each detection: {class_id, confidence, xyxy} in tile pixel coordinates (0–tile_size).
    """
    config = config or TilingConfig()
    h, w = image_bgr.shape[:2]

    if not image_needs_tiling(w, h, config):
        dets = predict_fn([image_bgr])[0]
        merged = class_aware_nms(dets, conf_threshold, config.nms_iou_threshold)
        return merged, [TileWindow(0, 0, w, h, 0, 0, 1.0)]

    windows = generate_tiles(image_bgr, config)
    all_global: List[dict] = []
    batch_size = max(1, config.inference_batch_size)

    for batch_start in range(0, len(windows), batch_size):
        batch_wins = windows[batch_start : batch_start + batch_size]
        tiles = [
            image_bgr[win.y0 : win.y1, win.x0 : win.x1]
            for win in batch_wins
        ]
        batch_dets = predict_fn(tiles)
        for win, dets in zip(batch_wins, batch_dets):
            all_global.extend(translate_detections_to_global(dets, win.x0, win.y0))

    merged = class_aware_nms(all_global, conf_threshold, config.nms_iou_threshold)
    return merged, windows
