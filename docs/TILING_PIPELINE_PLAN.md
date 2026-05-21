# Tiled training & inference pipeline — implementation plan

This document describes how to add **automatic dataset tiling at train time**, **reduced YOLO augmentations** for fine defects, and **tiled inference with full-image merge** — while keeping the **same dataset upload UX** (full-resolution YOLO zip, unchanged folder layout).

---

## 1. Goals

| Goal | Detail |
|------|--------|
| **No change to upload** | User still uploads `train/images`, `train/labels`, `val/...`, `data.yaml` with **full** images (e.g. 5000×5000). |
| **Preprocess on Start Training** | Tiling, label remap, and hyp selection run **before** `yolov9/train.py`. |
| **Do not mutate upload** | Original dataset under `datasets/<name>/` stays intact; tiles live in a derived cache. |
| **Train on tiles** | YOLO sees 1280×1280 (configurable) samples; `imgsz` matches tile size. |
| **Infer on full images** | Image test, batch, video frames: tile → predict → map to original coords → NMS merge. |
| **Reproducibility** | Save tiling + aug settings in `models/<run>/train_config.json` for inference to mirror training. |

---

## 2. Current behavior (baseline)

```
Upload zip → datasets/<name>/          (unchanged)
Start Training → prepare_data_yaml   → train.py @ cwd yolov9/
                 hyp.scratch-high.yaml   (mosaic 1.0, mixup 0.15, copy_paste 0.3)
                 imgsz default 640
Inference      → letterbox 640×640 hardcoded in inference_service.py
```

**Gaps:** No tiling; augmentations shrink/blur tiny defects; inference scale ≠ training scale for large images.

---

## 3. Target user flow

```
1. Upload dataset (same as today)
2. Training tab: optional "Enable tiling" + tile size / overlap (defaults ON for fine-defect mode)
3. Click Start Training
   → status: preprocessing → tiling train/val → writing data_tiled.yaml
   → status: training → yolov9 train.py on tiled cache
4. Inference tab: select model trained with tiling
   → app reads train_config.json → runs tiled inference automatically
```

---

## 4. High-level architecture

```
app/
  services/
    tiling_service.py      # NEW: tile images, remap YOLO labels, build tiled dataset cache
    training_service.py    # MODIFY: orchestrate preprocess → train
    inference_service.py   # MODIFY: tiled predict + merge; read tiling from config
  utils/
    yolo_labels.py         # NEW: norm ↔ pixel, intersect box with window, NMS merge helpers
data/
  hyps/
    hyp.fine-defect.yaml   # NEW: mosaic/mixup/copy_paste off, mild scale/hsv
```

**Storage layout (derived, not uploaded):**

```
datasets/<name>/                    # original (read-only during train)
datasets/<name>/.cache_tiled/
  manifest.json                     # tile params, source hashes, counts
  train/images/  train/labels/
  val/images/    val/labels/
  data.yaml                         # path → cache root, same class names
```

Re-run tiling only if manifest params change or source mtime changes (optional optimization v2).

---

## 5. Phase A — Tiling service (`tiling_service.py`)

### 5.1 Inputs

- `dataset_root`: `datasets/<name>/`
- Options (from API / defaults):

| Parameter | Default | Notes |
|-----------|---------|--------|
| `tile_size` | 1280 | Must be multiple of 32 |
| `overlap` | 0.20 | Fraction; step = `tile_size * (1 - overlap)` |
| `min_box_area_ratio` | 0.30 | Min fraction of box area inside tile to keep label |
| `skip_empty_tiles` | false | Keep empty tiles as negatives (recommended) |
| `image_extensions` | `.jpg`, `.png`, ... | Match existing dataset conventions |

### 5.2 Algorithm (per split: `train`, `val`)

For each `images/<id>.jpg` with `labels/<id>.txt`:

1. Load image `W×H` (e.g. 5000×5000).
2. Generate tile windows `(x0, y0, tile_size, tile_size)`:
   - `x0 in range(0, W - tile_size + 1, step)` plus last column flush to `W - tile_size`
   - same for `y0`
3. For each window, crop image → save as `{stem}_tile_{ix}_{iy}.jpg`.
4. For each YOLO line `cls xc yc bw bh` (normalized to full image):
   - Convert to pixel rect on full image.
   - Intersect with tile rect.
   - If intersection area / box area ≥ `min_box_area_ratio` (or center-in-tile rule):
     - Write new line with coords **normalized to tile** (0–1 relative to `tile_size`).
5. Write `labels/{stem}_tile_{ix}_{iy}.txt` (empty file if no boxes).

### 5.3 Train/val integrity

- Split must be by **source image stem**, not by tile:
  - All tiles from `board_042` go to the same split as `board_042`.
- Do not shuffle tiles across splits.

### 5.4 `data.yaml` for tiled cache

Copy class names / `nc` from original; set:

```yaml
path: <absolute path to .cache_tiled>
train: train/images
val: val/images
```

### 5.5 `manifest.json`

```json
{
  "version": 1,
  "source_dataset": "datasets/myset",
  "tile_size": 1280,
  "overlap": 0.2,
  "step": 1024,
  "source_image_count": { "train": 100, "val": 20 },
  "tile_count": { "train": 2500, "val": 500 },
  "created_at": "ISO8601"
}
```

### 5.6 Progress reporting

Expose counts to `training_state['logs']`:

- `Tiling train: 45/100 images...`
- `Created 2341 train tiles, 487 val tiles`

Run tiling in the **same background thread** as training (before `Popen(train.py)`), or a dedicated `preprocessing` status so the UI can show a distinct phase.

---

## 6. Phase B — Augmentation changes

### 6.1 New hyp file (project-owned)

Add `data/hyps/hyp.fine-defect.yaml` (or under `app/hyps/`) — **do not edit** upstream `yolov9/data/hyps/hyp.scratch-high.yaml` in place.

Suggested values:

```yaml
mosaic: 0.0
mixup: 0.0
copy_paste: 0.0
scale: 0.1        # avoid shrinking sub-pixel defects
degrees: 0.0
translate: 0.05
fliplr: 0.5
flipud: 0.0
hsv_h: 0.01
hsv_s: 0.3
hsv_v: 0.3
# keep lr0, box, cls, obj, dfl, etc. from scratch-high
```

### 6.2 Training command updates

In `training_service.start_training`:

| Flag | Value |
|------|--------|
| `--hyp` | path to `hyp.fine-defect.yaml` when tiling enabled |
| `--imgsz` | `tile_size` (default 1280, UI default updated) |
| `--close-mosaic` | `0` (redundant if mosaic=0) |
| `--batch-size` | UI default lowered when tiling (e.g. 4) |

Persist in `train_config.json`:

```json
{
  "tiling": {
    "enabled": true,
    "tile_size": 1280,
    "overlap": 0.2,
    "min_box_area_ratio": 0.3,
    "cache_path": "datasets/myset/.cache_tiled"
  },
  "hyp_file": "data/hyps/hyp.fine-defect.yaml",
  "dataset_path_original": "...",
  "dataset_path_training": ".../.cache_tiled"
}
```

### 6.3 UI toggle (v1)

- Checkbox: **Enable tiling for fine defects** (default: on or off per product decision).
- When off: current behavior (`hyp.scratch-high`, user `img_size`, no cache).
- When on: force or suggest `img_size = tile_size`, show note about longer preprocess + training.

---

## 7. Phase C — Training orchestration

### 7.1 `start_training` sequence

```
validate original dataset + data.yaml
prepare_data_yaml(original)          # existing
if tiling enabled:
    training_state.status = 'preprocessing'
    build_tiled_cache(...)           # NEW
    data_yaml_for_train = cache data.yaml
else:
    data_yaml_for_train = original data.yaml
clone yolov9 if missing              # existing
build train_cmd with hyp + imgsz + data_yaml_for_train
save train_config.json (with tiling block)
training_state.status = 'training'
run_training_thread(train_cmd)
```

### 7.2 Failure handling

- If tiling fails mid-way: delete partial `.cache_tiled` or mark stale; return error, do not start `train.py`.
- If training fails: keep cache for retry (same params → skip re-tile in v2).

### 7.3 Default hyperparameters (API)

When tiling enabled, server may override/suggest:

- `img_size`: 1280
- `batch_size`: 4 (or 2 for large GPU memory use)

Document in README.

---

## 8. Phase D — Tiled inference

### 8.1 When to use

Load `models/<run>/train_config.json`:

- If `tiling.enabled` → tiled path.
- Else → existing single letterbox path (backward compatible).

### 8.2 Image inference flow

```
Input image (W×H)  # e.g. 5000×5000
  → generate same tile grid as training (from manifest)
  → for each tile:
        crop → letterbox to imgsz (tile_size) → model.forward → NMS
        → scale boxes to tile pixel coords → add offset (x0, y0) → full image pixel coords
  → global NMS on all detections (iou_thres from config)
  → draw on full image / return JSON
```

### 8.3 Coordinate math

- Model output: normalized or letterboxed space → convert to **full image pixel** `(x1,y1,x2,y2)`.
- Merge: `torchvision.ops.nms` or `utils.general.non_max_suppression` on full-image boxes.
- Use same `conf_thres` / `iou_thres` as today.

### 8.4 Video inference

- Per frame: run tiled inference (expensive).
- Optional v2: frame downscale warning or ROI mode.
- Persist `imgsz` and tiling params from `train_config.json`; remove hardcoded `640` in `_letterbox_batch_tensor`.

### 8.5 Batch image test

- Same tiled path per file in `/api/test-images-batch`.

### 8.6 Refactor inference API

```python
def predict_image(model, image_bgr, conf, iou, tiling_config=None):
    if tiling_config and tiling_config.get("enabled"):
        return predict_image_tiled(...)
    return predict_image_single(...)
```

---

## 9. Phase E — UI & API

### 9.1 Training API (`POST /api/train`)

Add optional body fields:

```json
{
  "enable_tiling": true,
  "tile_size": 1280,
  "tile_overlap": 0.2
}
```

### 9.2 Training status (`GET /api/training-status`)

Add status values:

- `preprocessing` (tiling)
- `training`
- `completed` / `failed` / `stopped`

Include `preprocess_progress` if feasible (images done / total).

### 9.3 Frontend (`training.js`, `index.html`)

- Tiling section under hyperparameters.
- Progress text: "Building tiles…" vs "Training epoch…".
- Default `imgSize` 1280 when tiling checked.

### 9.4 Inference UI

- No extra user step if model has tiling in config (auto).
- Tooltip on model select: "Tiled model — inference uses sliding windows."

---

## 10. Implementation phases (recommended order)

| Phase | Deliverable | Depends on |
|-------|-------------|------------|
| **P0** | `app/utils/yolo_labels.py` + unit tests for box intersect/remap | — |
| **P1** | `tiling_service.build_tiled_cache()` + CLI script for manual test | P0 |
| **P2** | `hyp.fine-defect.yaml` + wire `training_service` preprocess + config | P1 |
| **P3** | Training UI + API fields + preprocessing status | P2 |
| **P4** | `predict_image_tiled()` + `/api/test-image` | P2, trained model |
| **P5** | Video + batch + live webcam paths | P4 |
| **P6** | README + cache invalidation polish | P1–P5 |

**MVP:** P0 → P2 → P4 (train + single-image test). Video can follow in P5.

---

## 11. Testing plan

| Test | Expect |
|------|--------|
| Tile 5000×5000, 1 box center | Box appears in exactly one (or overlap: few) tile labels |
| Box on tile edge | Appears in overlapping tiles; merge NMS → 1 box at inference |
| Empty label image | Tiles with empty `.txt` if `skip_empty_tiles=false` |
| Val image only in val | No tile from val source in train cache |
| Train without tiling | Identical to current behavior |
| Retrain same dataset | Cache rebuild or hash skip |
| Inference 5000 image with tiled model | Detections visible on full-res export |

---

## 12. Risks & mitigations

| Risk | Mitigation |
|------|------------|
| Disk space (25× images) | Cache under dataset; document size; optional `skip_empty_tiles` |
| Long preprocess wait | Status `preprocessing`; log tile counts |
| Train/val leakage | Split by source stem before tiling |
| Old models without tiling config | Default to non-tiled inference |
| GPL yolov9 untouched | Hyp file in **app** repo; pass absolute `--hyp` path |

---

## 13. Config summary (recommended defaults)

```yaml
# User upload — unchanged
train/images/*.jpg   # 5000×5000
train/labels/*.txt   # YOLO normalized to full image

# On Start Training (tiling ON)
tile_size: 1280
overlap: 0.20
imgsz: 1280
batch_size: 4
hyp: hyp.fine-defect.yaml
mosaic/mixup/copy_paste: 0

# Inference (auto from train_config.json)
same tile_size, overlap, imgsz, global NMS
```

---

## 14. Out of scope (v1)

- Selective tiling per class (all classes tiled in v1 per latest decision).
- Online tiling during upload (only at train time).
- SAHI as external dependency (native implementation first).
- Editing original dataset in place.

---

## 15. README updates (after implementation)

- Document tiling checkbox, defaults, cache folder, longer first-epoch time.
- Note disk usage and that inference on large images is slower but matches training.
