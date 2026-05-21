# Tiling & Inference Implementation Status

Tracks progress against [docs/tiling_inference_spec.md](docs/tiling_inference_spec.md).

**Last updated:** 2026-05-20

---

## Summary

| Area | Status | Notes |
|------|--------|-------|
| Shared `tiling/` module | Done | ROI, grid, labels, dataset, inference |
| Stage A — dataset tiling | Done | Cache at `datasets/<name>/.cache_tiled/` |
| Stage B — tiled inference | Done | Auto from `train_config.json` |
| Training integration | Done | Preprocess phase + `hyp.fine-defect.yaml` |
| API — tiling preview | Done | `POST /api/tiling/preview` |
| UI — enable tiling checkbox | Done | Training tab |
| Unit tests | Done | `tests/test_tiling.py` |
| SAHI alternative | Not started | Spec optional path |
| Incremental cache (fingerprint) | Done | Skips re-tile if source + config unchanged |

---

## Module checklist (`tiling/`)

| File | Spec section | Status |
|------|----------------|--------|
| `config.py` | Configuration defaults | Done |
| `roi.py` | ROI mask (Otsu + closing) | Done |
| `tiler.py` | Tile grid + ROI filter | Done |
| `labels.py` | YOLO remap + class-aware NMS | Done |
| `dataset.py` | Stage A orchestrator | Done |
| `inference.py` | Stage B tile + merge | Done |

---

## Stage A — Training dataset tiling

| Requirement | Status |
|-------------|--------|
| Read actual image dimensions | Done |
| ROI mask with fallback to full image | Done |
| Overlap grid with `min()` clamp | Done |
| Skip tiles below `roi_min_overlap` | Done |
| Remap labels with `min_box_visibility` | Done |
| Positive / negative tile classification | Done |
| Negative subsampling (`neg_to_pos_ratio`) | Done |
| Tile naming `stem__tile_x0_y0.jpg` | Done |
| Output `data.yaml` + `manifest.json` | Done |
| Sanity logging (counts, class distribution) | Done |
| Do not mutate original upload | Done (`.cache_tiled`) |
| Reuse cache when dataset unchanged | Done (`source_fingerprint` in manifest) |

---

## Stage B — Inference tiling + merge

| Requirement | Status |
|-------------|--------|
| Same tiling logic as Stage A | Done |
| Batch tile inference | Done |
| Translate to source coordinates | Done |
| Class-aware NMS (IoU 0.5) | Done |
| Annotated image + JSON detections | Done |
| Small images skip tiling | Done |
| Video frames use tiled path when trained with tiling | Done |

---

## App integration

| Component | Status |
|-----------|--------|
| `app/services/tiling_service.py` | Done |
| `training_service.start_training` preprocessing | Done |
| `train_config.json` tiling block | Done |
| `inference_service` tiled path | Done |
| `POST /api/train` tiling params | Done |
| `POST /api/tiling/preview` | Done |
| `data/hyps/hyp.fine-defect.yaml` | Done |

---

## Spec testing checklist

| Test | Status |
|------|--------|
| Tiles cover ROI / boundary boxes visible | Partial (unit tests) |
| Remapped labels align on tiles | Manual via preview API |
| Negative subsampling ratio | Tested |
| Inference NMS deduplication | Tested |
| Images without labels | Supported |
| Multiple boxes per image | Supported |
| Tile filenames encode origin | Tested |
| `data.yaml` paths in tiled cache | Done |

---

## How to use

1. Upload a YOLO dataset (unchanged).
2. Enable **Enable tiling for fine defects** on the Training tab (default on).
3. Start training — logs show `preprocessing` then tiling stats, then `training`.
4. Run image/video inference with the trained run — tiling is applied automatically when `train_config.json` has `tiling.enabled: true`.

**Preview before training:**

```bash
curl -X POST http://localhost:5000/api/tiling/preview \
  -H "Content-Type: application/json" \
  -d '{"dataset_path": "datasets/your_dataset", "tile_size": 640}'
```

**Run tests:**

```bash
python -m pytest tests/test_tiling.py -v
```

---

## Tiled cache behavior

- **Not temporary.** Tiles live under `datasets/<name>/.cache_tiled/` until you delete that folder or the source dataset / tiling settings change.
- **Original upload** at `datasets/<name>/` is never modified.
- **Skip re-tiling** when starting another training run on the same dataset if:
  - train/val images or labels changed (mtime/size),
  - `data.yaml` changed,
  - tiling parameters changed (tile size, overlap, ROI, etc.), or
  - tiling seed changed (affects negative-tile subsampling).
- **Force rebuild:** pass `"force_rebuild_tiles": true` in the `/api/train` JSON body.

## Known limitations / follow-ups

- Tiling runs synchronously before training when cache is stale (large datasets may take minutes on CPU).
- No UI button yet for preview (API only).
- `TILING_PIPELINE_PLAN.md` suggested 1280px tiles; this implementation follows the spec default of **640** (matches `imgsz`).
- ONNX tiled batch path uses the same batching as PyTorch but is less tested.
