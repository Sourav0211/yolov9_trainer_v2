"""Tiling configuration defaults from docs/tiling_inference_spec.md."""

from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional


@dataclass
class TilingConfig:
    tile_size: int = 2000
    grid_count: int = 3
    overlap_ratio: float = 0.25
    min_box_visibility: float = 0.3
    neg_to_pos_ratio: int = 3
    roi_mask: bool = True
    roi_min_overlap: float = 0.05
    inference_batch_size: int = 8
    nms_iou_threshold: float = 0.5

    @property
    def stride(self) -> int:
        """Nominal stride for a square image where (dim - tile_size) // (grid_count - 1) applies."""
        if self.grid_count <= 1:
            return 0
        return int(self.tile_size * (1 - self.overlap_ratio))

    @staticmethod
    def stride_for_dim(image_dim: int, tile_size: int, grid_count: int) -> int:
        if grid_count <= 1 or image_dim <= tile_size:
            return 0
        return (image_dim - tile_size) // (grid_count - 1)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "TilingConfig":
        if not data:
            return cls()
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in known})
