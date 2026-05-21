"""Tests for tiling module (docs/tiling_inference_spec.md)."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from tiling import TilingConfig, tile_dataset
from tiling.cache import compute_dataset_fingerprint, tiled_cache_is_valid
from tiling.config import TilingConfig as TC
from tiling.inference import translate_detections_to_global
from tiling.labels import (
    YoloBox,
    class_aware_nms,
    format_yolo_line,
    parse_yolo_label_file,
    remap_box_to_tile,
    yolo_to_pixel,
)
from tiling.tiler import compute_tile_grid, generate_tiles, image_needs_tiling, tile_filename


def test_tile_grid_3x3_on_5000():
    config = TilingConfig(tile_size=2000, grid_count=3)
    windows = compute_tile_grid(5000, 5000, config)
    assert len(windows) == 9
    assert TC.stride_for_dim(5000, 2000, 3) == 1500
    assert config.stride == 1500
    for x0, y0, x1, y1, row, col in windows:
        assert x1 - x0 == 2000
        assert y1 - y0 == 2000
    assert (0, 0, 2000, 2000, 0, 0) in windows
    assert (3000, 3000, 5000, 5000, 2, 2) in windows


def test_box_near_boundary_kept_in_one_tile():
    config = TilingConfig(tile_size=2000, grid_count=3, min_box_visibility=0.3, roi_mask=False)
    box = yolo_to_pixel(YoloBox(0, 0.5, 0.5, 0.05, 0.05), 5000, 5000)
    image = np.zeros((5000, 5000, 3), dtype=np.uint8)
    mask = np.ones((5000, 5000), dtype=np.uint8)
    kept = 0
    for win in generate_tiles(image, config, mask=mask):
        yb = remap_box_to_tile(
            box, win.x0, win.y0, win.x1, win.y1, 2000, config.min_box_visibility
        )
        if yb is not None:
            kept += 1
    assert kept >= 1


def test_negative_subsampling_ratio(tmp_path=None):
    import tempfile
    if tmp_path is None:
        tmp_path = Path(tempfile.mkdtemp())
    root = tmp_path / "ds"
    for split in ("train", "val"):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)

    img = np.full((5000, 5000, 3), 200, dtype=np.uint8)
    cv2.rectangle(img, (1500, 1500), (3500, 3500), (50, 50, 50), -1)
    stem = "part_001"
    cv2.imwrite(str(root / "train" / "images" / f"{stem}.jpg"), img)
    (root / "train" / "labels" / f"{stem}.txt").write_text("0 0.6 0.6 0.05 0.05\n")

    clean = np.full((5000, 5000, 3), 200, dtype=np.uint8)
    cv2.imwrite(str(root / "train" / "images" / "clean_001.jpg"), clean)
    (root / "train" / "labels" / "clean_001.txt").write_text("")

    (root / "data.yaml").write_text(
        "path: .\ntrain: train/images\nval: val/images\nnc: 1\nnames: ['defect']\n"
    )

    cache = root / ".cache_tiled"
    config = TilingConfig(
        tile_size=2000,
        grid_count=3,
        neg_to_pos_ratio=3,
        roi_mask=False,
    )
    manifest = tile_dataset(root, cache, config=config, seed=1)

    summary = manifest["summary"]
    pos = summary["positive_tiles"]
    neg = summary["negative_tiles_kept"]
    if pos > 0:
        assert neg <= pos * config.neg_to_pos_ratio


def test_tile_filename_encodes_grid_position():
    assert tile_filename("img", 0, 1, ".jpg") == "img__tile_0_1.jpg"


def test_translate_detections_no_scale():
    dets = [{"class_id": 0, "confidence": 0.9, "xyxy": [10, 20, 50, 60]}]
    global_dets = translate_detections_to_global(dets, 1500, 2000)
    assert global_dets[0]["xyxy"] == [1510, 2020, 1550, 2060]


def test_class_aware_nms_deduplicates():
    dets = [
        {"class_id": 0, "confidence": 0.9, "xyxy": [10, 10, 50, 50]},
        {"class_id": 0, "confidence": 0.8, "xyxy": [12, 12, 48, 48]},
        {"class_id": 1, "confidence": 0.85, "xyxy": [12, 12, 48, 48]},
    ]
    merged = class_aware_nms(dets, 0.25, 0.5)
    assert len(merged) == 2


def test_small_image_skips_tiling():
    assert not image_needs_tiling(500, 400, TilingConfig(tile_size=2000))


def test_cache_reuse_when_unchanged(tmp_path=None):
    import tempfile
    if tmp_path is None:
        tmp_path = Path(tempfile.mkdtemp())
    root = tmp_path / "ds"
    for split in ("train", "val"):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)

    img = np.zeros((5000, 5000, 3), dtype=np.uint8)
    cv2.imwrite(str(root / "train" / "images" / "a.jpg"), img)
    (root / "train" / "labels" / "a.txt").write_text("")
    cv2.imwrite(str(root / "val" / "images" / "b.jpg"), img)
    (root / "val" / "labels" / "b.txt").write_text("")
    (root / "data.yaml").write_text(
        "path: .\ntrain: train/images\nval: val/images\nnc: 1\nnames: ['x']\n"
    )

    cache = root / ".cache_tiled"
    config = TilingConfig(tile_size=2000, grid_count=3, roi_mask=False)
    tile_dataset(root, cache, config=config, seed=1)
    assert tiled_cache_is_valid(cache, root, config, seed=1)[0]

    (root / "train" / "labels" / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    assert not tiled_cache_is_valid(cache, root, config, seed=1)[0]


def test_label_clamp_and_parse(tmp_path=None):
    import tempfile
    if tmp_path is None:
        tmp_path = Path(tempfile.mkdtemp())
    lp = tmp_path / "lbl.txt"
    lp.write_text("0 1.05 0.5 0.1 0.1\n")
    boxes = parse_yolo_label_file(lp, 100, 100)
    pb = yolo_to_pixel(boxes[0], 100, 100)
    assert pb.x2 <= 100


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("ALL PASSED")
