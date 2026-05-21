"""ROI mask generation for tiling (Otsu + morphological closing)."""

import cv2
import numpy as np


def _roi_mask_on_array(gray: np.ndarray, h: int, w: int) -> np.ndarray:
    """Build ROI mask from a grayscale image (h, w)."""

    try:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    except cv2.error:
        return np.ones((h, w), dtype=np.uint8)

    fg_ratio = (binary > 0).mean()
    if fg_ratio > 0.85 or fg_ratio < 0.05:
        return np.ones((h, w), dtype=np.uint8)

    if fg_ratio > 0.5:
        binary = cv2.bitwise_not(binary)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.ones((h, w), dtype=np.uint8)

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.01 * h * w:
        return np.ones((h, w), dtype=np.uint8)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [largest], -1, 1, thickness=cv2.FILLED)
    return mask


def generate_roi_mask(image_bgr: np.ndarray, *, max_dim: int = 4096) -> np.ndarray:
    """
    Binary mask: 1 inside part region, 0 elsewhere.
    Falls back to all-ones mask when Otsu cannot separate foreground.

    Very large images are downscaled for mask generation only (much faster).
    """
    h, w = image_bgr.shape[:2]
    if max(h, w) <= max_dim:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        return _roi_mask_on_array(gray, h, w)

    scale = max_dim / max(h, w)
    sw, sh = int(w * scale), int(h * scale)
    small = cv2.resize(image_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mask_small = _roi_mask_on_array(gray, sh, sw)
    return cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
