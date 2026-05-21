"""YOLO label parsing, tile remapping, and class-aware NMS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np


@dataclass
class YoloBox:
    cls: int
    cx: float
    cy: float
    w: float
    h: float


@dataclass
class PixelBox:
    cls: int
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


def parse_yolo_label_file(
    label_path,
    img_w: int,
    img_h: int,
) -> List[YoloBox]:
    boxes: List[YoloBox] = []
    try:
        text = label_path.read_text(encoding="utf-8").strip()
    except OSError:
        return boxes
    if not text:
        return boxes

    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        cx, cy, w, h = map(float, parts[1:5])
        boxes.append(YoloBox(cls=cls, cx=cx, cy=cy, w=w, h=h))
    return boxes


def yolo_to_pixel(box: YoloBox, img_w: int, img_h: int) -> PixelBox:
    abs_cx = box.cx * img_w
    abs_cy = box.cy * img_h
    abs_w = box.w * img_w
    abs_h = box.h * img_h
    x1 = abs_cx - abs_w / 2
    y1 = abs_cy - abs_h / 2
    x2 = abs_cx + abs_w / 2
    y2 = abs_cy + abs_h / 2
    x1 = max(0.0, min(x1, img_w))
    y1 = max(0.0, min(y1, img_h))
    x2 = max(0.0, min(x2, img_w))
    y2 = max(0.0, min(y2, img_h))
    return PixelBox(cls=box.cls, x1=x1, y1=y1, x2=x2, y2=y2)


def pixel_to_yolo(box: PixelBox, base_w: int, base_h: int) -> YoloBox:
    w = max(0.0, box.x2 - box.x1)
    h = max(0.0, box.y2 - box.y1)
    cx = (box.x1 + box.x2) / 2 / base_w
    cy = (box.y1 + box.y2) / 2 / base_h
    return YoloBox(
        cls=box.cls,
        cx=cx,
        cy=cy,
        w=w / base_w,
        h=h / base_h,
    )


def remap_box_to_tile(
    box: PixelBox,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    tile_size: int,
    min_visibility: float,
) -> YoloBox | None:
    ix1 = max(box.x1, x0)
    iy1 = max(box.y1, y0)
    ix2 = min(box.x2, x1)
    iy2 = min(box.y2, y1)
    if ix2 <= ix1 or iy2 <= iy1:
        return None

    inter_area = (ix2 - ix1) * (iy2 - iy1)
    orig_area = box.area
    if orig_area <= 0:
        return None
    visibility = inter_area / orig_area
    if visibility < min_visibility:
        return None

    local = PixelBox(
        cls=box.cls,
        x1=ix1 - x0,
        y1=iy1 - y0,
        x2=ix2 - x0,
        y2=iy2 - y0,
    )
    return pixel_to_yolo(local, tile_size, tile_size)


def format_yolo_line(box: YoloBox) -> str:
    return f"{box.cls} {box.cx:.6f} {box.cy:.6f} {box.w:.6f} {box.h:.6f}"


def _iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def class_aware_nms(
    detections: List[dict],
    conf_threshold: float,
    iou_threshold: float,
) -> List[dict]:
    """
    detections: list of dicts with keys class_id, confidence, xyxy (pixel coords).
    """
    filtered = [d for d in detections if d.get("confidence", 0) >= conf_threshold]
    if not filtered:
        return []

    by_class: dict[int, List[dict]] = {}
    for det in filtered:
        cid = int(det.get("class_id", det.get("cls", 0)))
        by_class.setdefault(cid, []).append(det)

    kept: List[dict] = []
    for cid, dets in by_class.items():
        dets = sorted(dets, key=lambda d: d["confidence"], reverse=True)
        active = list(dets)
        while active:
            best = active.pop(0)
            kept.append(best)
            remaining = []
            for other in active:
                if _iou_xyxy(best["xyxy"], other["xyxy"]) < iou_threshold:
                    remaining.append(other)
            active = remaining
    return kept
