"""Tile grid generation shared by dataset tiling and inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from tiling.config import TilingConfig
from tiling.roi import generate_roi_mask


@dataclass
class TileWindow:
    x0: int
    y0: int
    x1: int
    y1: int
    row: int
    col: int
    roi_overlap_ratio: float

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


def image_needs_tiling(width: int, height: int, config: TilingConfig) -> bool:
    return width > config.tile_size or height > config.tile_size


def compute_tile_grid(
    width: int,
    height: int,
    config: TilingConfig,
) -> List[Tuple[int, int, int, int, int, int]]:
    """
    Return list of (x0, y0, x1, y1, row, col) for a grid_count × grid_count grid.

    Origins along each axis use stride = (image_dim - tile_size) // (grid_count - 1).
    The last row/column is flushed to the far edge so tiles stay tile_size when possible.
    """
    tile = config.tile_size
    gc = config.grid_count

    if width <= tile and height <= tile:
        return [(0, 0, width, height, 0, 0)]

    n_cols = gc if width > tile else 1
    n_rows = gc if height > tile else 1
    stride_x = TilingConfig.stride_for_dim(width, tile, gc) if width > tile else 0
    stride_y = TilingConfig.stride_for_dim(height, tile, gc) if height > tile else 0

    windows: List[Tuple[int, int, int, int, int, int]] = []
    seen: set[Tuple[int, int]] = set()
    for row in range(n_rows):
        for col in range(n_cols):
            x0 = col * stride_x if width > tile else 0
            y0 = row * stride_y if height > tile else 0
            if col == n_cols - 1 and width > tile:
                x0 = width - tile
            if row == n_rows - 1 and height > tile:
                y0 = height - tile
            x1 = min(x0 + tile, width)
            y1 = min(y0 + tile, height)
            if x1 - x0 < tile and width >= tile:
                x0 = max(0, x1 - tile)
            if y1 - y0 < tile and height >= tile:
                y0 = max(0, y1 - tile)
            x1 = min(x0 + tile, width)
            y1 = min(y0 + tile, height)

            key = (row, col)
            if key in seen:
                continue
            seen.add(key)
            windows.append((x0, y0, x1, y1, row, col))
    return windows


def generate_tiles(
    image_bgr: np.ndarray,
    config: TilingConfig,
    mask: Optional[np.ndarray] = None,
) -> List[TileWindow]:
    h, w = image_bgr.shape[:2]
    if not image_needs_tiling(w, h, config):
        return [TileWindow(0, 0, w, h, 0, 0, 1.0)]

    if mask is None and config.roi_mask:
        mask = generate_roi_mask(image_bgr)
    elif mask is None:
        mask = np.ones((h, w), dtype=np.uint8)

    windows = []
    for x0, y0, x1, y1, row, col in compute_tile_grid(w, h, config):
        tile_mask = mask[y0:y1, x0:x1]
        tile_area = (y1 - y0) * (x1 - x0)
        roi_overlap = float(tile_mask.sum()) / tile_area if tile_area > 0 else 0.0
        if config.roi_mask and roi_overlap < config.roi_min_overlap:
            continue

        windows.append(TileWindow(x0, y0, x1, y1, row, col, roi_overlap))
    return windows


def tile_filename(stem: str, row: int, col: int, ext: str) -> str:
    """Encode grid position for debugging (__tile_0_1 = row 0, col 1)."""
    return f"{stem}__tile_{row}_{col}{ext}"
