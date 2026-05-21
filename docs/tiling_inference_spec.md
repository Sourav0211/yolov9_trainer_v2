# Tiling & Inference Strategy Spec — YOLO Small Defect Detection

## Context

- **Task:** Detect small defects on high-resolution part images where naive resizing destroys the defect signal
- **Source images:** High resolution (e.g., 5000×5000 px), part occupies a region of interest with mostly background elsewhere
- **Defect scale:** Small features (often sub-millimeter to a few millimeters) that occupy only a handful of pixels at model input resolution after naive resize
- **Model input:** 640×640 (YOLOv9 / WongKinYiu repo)
- **Constraint:** Resizing the full image down to 640×640 produces an ~8× downscale, which pushes small defects below YOLO's reliable detection floor (~8-10 px on the smallest object dimension)

---

## Pipeline Integration Points

The existing app pipeline does:

1. User uploads dataset (YOLO format: `images/` + `labels/` with `.txt` files)
2. User sets hyperparameters (epochs, batch size, image size)
3. Training runs
4. Model saved
5. Inference endpoint runs on uploaded test images

**Two new preprocessing stages must be inserted:**

- **Stage A (before training):** Tile the uploaded dataset → produce a tiled dataset that replaces the original for training
- **Stage B (during inference):** Tile the input image → run inference on tiles → merge predictions back to original coordinates

Both stages share the same tiling logic. Build it as a shared module.

---

## Stage A: Training Dataset Tiling

### Input

Directory structure (YOLO format):

```
dataset/
  images/train/*.jpg          # high-res source images
  images/val/*.jpg
  labels/train/*.txt          # YOLO format: class cx cy w h (normalized)
  labels/val/*.txt
  data.yaml
```

### Output

Same structure, but with tiled images (640×640) and remapped labels:

```
dataset_tiled/
  images/train/*.jpg          # 640×640 tiles
  images/val/*.jpg
  labels/train/*.txt          # remapped to tile coordinates
  labels/val/*.txt
  data.yaml                   # copy of original with paths updated
```

### Tiling Parameters

```python
TILE_SIZE = 640
OVERLAP_RATIO = 0.25            # 25% overlap → 160 px overlap between adjacent tiles
STRIDE = int(TILE_SIZE * (1 - OVERLAP_RATIO))   # 480
MIN_BOX_VISIBILITY = 0.3        # drop boxes where <30% of original area survives clipping
NEG_TO_POS_RATIO = 3            # keep 3 negative tiles per positive tile (random sample)
ROI_MASK = True                 # mask out background before tiling
ROI_MIN_OVERLAP = 0.05          # skip tiles with <5% ROI content
```

### Algorithm

**For each source image:**

#### 1. Load image

Don't assume fixed size — read actual dimensions from the file.

#### 2. Generate ROI mask (if `ROI_MASK=True`)

> **ROI (Region of Interest)** = the part of the image containing the actual subject. The goal is to skip tiles that are pure background.

- Convert to grayscale
- Apply **Otsu threshold** to separate the part from background
  > *Otsu threshold = automatic threshold selection algorithm that picks the value that best separates foreground/background based on the pixel intensity histogram*
- Apply **morphological closing** (kernel ~15px) to fill small gaps in the part silhouette
  > *Morphological closing = dilation followed by erosion; fills small holes and connects nearby regions in a binary mask*
- Find the largest contour → this is the part
- Create a binary mask: 1 inside the part region, 0 elsewhere
- **Fallback:** if Otsu fails (e.g., low contrast, part fills frame), default to processing the entire image (set mask to all 1s)

#### 3. Compute tile grid

```python
n_tiles_x = ceil((W - TILE_SIZE) / STRIDE) + 1
n_tiles_y = ceil((H - TILE_SIZE) / STRIDE) + 1

# For each tile position (i, j):
x0 = min(i * STRIDE, W - TILE_SIZE)
y0 = min(j * STRIDE, H - TILE_SIZE)
x1, y1 = x0 + TILE_SIZE, y0 + TILE_SIZE
```

The `min()` clamp ensures the last row/column of tiles doesn't go out of bounds; they'll just have more overlap with the previous tile, which is fine.

#### 4. Filter tiles by ROI overlap

For each tile, compute:

```python
roi_overlap_ratio = sum(mask[y0:y1, x0:x1]) / (TILE_SIZE * TILE_SIZE)
```

**Skip tiles where `roi_overlap_ratio < ROI_MIN_OVERLAP` (0.05).** These are essentially pure background and add no value.

#### 5. Load and remap labels

Read source `.txt`: each line is `class cx cy w h` (normalized 0-1 to source dims).

Convert to absolute pixel coordinates:

```python
abs_cx, abs_cy = cx * W, cy * H
abs_w, abs_h   = w * W, h * H
box_x1, box_y1 = abs_cx - abs_w/2, abs_cy - abs_h/2
box_x2, box_y2 = abs_cx + abs_w/2, abs_cy + abs_h/2
```

#### 6. For each kept tile, transform boxes

For each box, compute intersection with the tile `(x0, y0, x1, y1)`:

```python
ix1, iy1 = max(box_x1, x0), max(box_y1, y0)
ix2, iy2 = min(box_x2, x1), min(box_y2, y1)
if ix2 <= ix1 or iy2 <= iy1:
    continue  # no overlap, skip this box
```

Compute visibility:

```python
visibility = intersection_area / original_box_area
```

**If `visibility < MIN_BOX_VISIBILITY` (0.3): drop this box for this tile.**

Otherwise, translate to tile-local coords and convert back to YOLO normalized form:

```python
new_x1, new_y1 = ix1 - x0, iy1 - y0
new_x2, new_y2 = ix2 - x0, iy2 - y0
# Then convert to normalized (cx, cy, w, h) using TILE_SIZE as the base
```

#### 7. Classify the tile

- `positive_tile` = at least one valid (kept) box after step 6
- `negative_tile` = no valid boxes

#### 8. Save tiles

- Save **all positive tiles** with their remapped labels
- For **negative tiles**: collect them, then after processing all images, randomly subsample to maintain `NEG_TO_POS_RATIO` overall (3 negatives per 1 positive across the whole dataset)
- For negative tiles, write an empty `.txt` file (YOLO convention for "no objects")

#### 9. Naming convention

- Original: `image_001.jpg`
- Tiles: `image_001__tile_x0_y0.jpg` (encode tile origin in filename — needed for debugging and for inference merge)

### Output: `data.yaml`

Copy the user's original `data.yaml`, update only the `path` field to point to `dataset_tiled/`. Keep class names and counts identical.

### Sanity Logging

After tiling, log:

- Total source images: N
- Total tiles generated: M
- Positive tiles: P
- Negative tiles kept: Q
- Average tiles per image: M/N
- Class distribution before vs after (should be similar)

---

## Stage B: Inference Tiling + Merging

For each test image:

### 1. Tile generation

- Use **identical** tiling logic as Stage A (same `TILE_SIZE`, `OVERLAP_RATIO`, ROI masking)
- Store each tile's origin `(x0, y0)` alongside the tile image

### 2. Batch inference

- Run YOLO on all tiles (batch them for speed; recommended batch size 8-16 depending on GPU memory)
- Collect predictions per tile: `[class, x1, y1, x2, y2, confidence]` in tile-local pixel coords

### 3. Translate predictions to source coordinates

For each prediction in a tile at origin `(x0, y0)`:

```python
global_x1 = x1 + x0
global_y1 = y1 + y0
global_x2 = x2 + x0
global_y2 = y2 + y0
```

Append to a global predictions list.

### 4. Merge with NMS

Apply **class-aware Non-Maximum Suppression** across all global predictions.

> **NMS (Non-Maximum Suppression)** = removes overlapping duplicate boxes. When two boxes overlap by more than the IoU threshold, keep the one with higher confidence and discard the other. Class-aware means only boxes of the same class compete with each other.
>
> **IoU (Intersection over Union)** = area of overlap between two boxes divided by area of their union. Ranges 0 (no overlap) to 1 (identical).

- Use **IoU threshold = 0.5** (standard)
- Use confidence threshold matching whatever the user sets in inference settings (default 0.25)
- Output: deduplicated list of predictions in source-image coordinates

### 5. Return to user

- Render boxes on the original full-resolution image
- Return both the annotated image and the JSON of detections

### Alternative: Use SAHI library

[**SAHI** (Slicing Aided Hyper Inference)](https://github.com/obss/sahi) implements steps 1-4 with a clean API and supports YOLO directly.

> *SAHI = a library purpose-built for small object detection via slicing high-res images, running inference per slice, and merging predictions back via NMS.*

If using SAHI:

- `slice_height=640, slice_width=640, overlap_height_ratio=0.25, overlap_width_ratio=0.25`
- `postprocess_type="NMS"`, `postprocess_match_threshold=0.5`

**Note:** SAHI does NOT do ROI masking. Either pre-mask the image (set background to a neutral color) or accept that you'll run inference on background tiles (slightly slower but no correctness impact since they'll produce zero detections).

---

## Module Structure (Suggested)

```
tiling/
  __init__.py
  roi.py            # generate_roi_mask(image) → binary mask
  tiler.py          # generate_tiles(image, mask) → list of (tile, x0, y0, roi_ratio)
  labels.py         # remap_labels(boxes, tile_origin, tile_size, min_vis) → tile boxes
  dataset.py        # tile_dataset(input_dir, output_dir, config) → orchestrator for Stage A
  inference.py      # tile_and_predict(image, model, config) → merged predictions for Stage B
```

---

## Configuration (Expose to User, Optional)

Most users won't touch these, but allow override via advanced settings:

| Param | Default | When to change |
|---|---|---|
| `tile_size` | 640 | Match to `imgsz` if user changes it |
| `overlap_ratio` | 0.25 | Increase to 0.35 if defects are larger or near tile edges often |
| `min_box_visibility` | 0.3 | Lower (0.2) if too many edge defects are being dropped |
| `neg_to_pos_ratio` | 3 | Increase if trained model has high false-positive rate |
| `roi_mask` | True | Disable if parts don't have clean background separation |
| `roi_min_overlap` | 0.05 | Increase to be more aggressive about skipping near-empty tiles |

---

## Validation Step (Build Into UI If Possible)

Before kicking off full training, run the tiler on **2-3 images** and:

1. Save a visualization: original image with tile grid overlaid + ground truth boxes shown
2. Save 5 sample tiles with their remapped boxes drawn
3. Show the user the tile count and class distribution stats

This catches misconfigured datasets before the user wastes hours on training.

---

## Edge Cases to Handle

### 1. Image dimensions not divisible by stride
Handle via the `min(...)` clamp in tile origin calculation. The last tile in each row/column will overlap more with its neighbor — this is fine.

### 2. Empty label files
Some images may have no defects (clean parts used as negative examples). Process them normally — all their tiles will be negative tiles, subject to the `NEG_TO_POS_RATIO` subsampling.

### 3. Boxes spanning multiple tiles
This is the whole point of overlap. With 25% overlap, any box smaller than 160 px (the overlap width) is guaranteed to appear fully visible in at least one tile. Larger defects may always be partially clipped — that's why `MIN_BOX_VISIBILITY` matters.

### 4. Source image not the expected size
Don't hardcode dimensions. Read actual size from the file. Pipeline should work for any input size as long as it's larger than `TILE_SIZE`. If smaller, skip tiling and let user resize normally.

### 5. YOLO label format edge cases
Some labels may have boxes that extend slightly outside [0, 1] (e.g., 0.001 over due to annotation tool rounding). Clamp box coords to `[0, W]` and `[0, H]` before any processing.

### 6. Inference on small images
If a test image is smaller than `TILE_SIZE`, skip tiling and run inference directly (after resize if needed).

### 7. Multiple defect classes with different size profiles
If some defect classes are much larger than others, the 25% overlap may be insufficient for the larger ones. Two options:
- Increase `overlap_ratio` globally
- Use class-aware `min_box_visibility` (lower threshold for larger defect classes)

---

## Testing Checklist

- [ ] Tiles cover the full ROI (no defect ever falls entirely outside all tiles)
- [ ] A defect box near a tile boundary appears in at least one tile with visibility > 0.3
- [ ] Remapped labels visually align with the defect when overlaid on the tile
- [ ] Negative tile subsampling produces the expected ratio
- [ ] Inference NMS correctly deduplicates: a defect in the overlap zone of two tiles produces ONE final box, not two
- [ ] Pipeline handles images without any labels (pure negatives)
- [ ] Pipeline handles label files with multiple boxes per image
- [ ] Tile filenames encode origin coords so inference can reconstruct positions
- [ ] data.yaml in tiled dataset correctly points to new paths and preserves class names

---

## Performance Notes

- **Stage A** is a one-time cost per dataset upload. For 100 source images at 5000×5000, expect ~1-2 minutes on CPU.
- **Stage B** adds latency to inference. For one 5000×5000 image with ~20 tiles, expect ~1-3 seconds on a modern GPU (vs. ~50ms for direct inference). If latency matters, batch all tiles in one forward pass.
- **Disk usage:** ~20 tiles × ~50KB per JPEG = ~1MB per source image. Even 1000 source images = ~1GB. Negligible.

---

## Key Design Principles

1. **The ROI mask keeps the dataset size reasonable.** Without it, you'd generate 60+ tiles per image, most of them pure background. With it, tile count drops to ~15-25 per image.
2. **Overlap is non-negotiable.** Without it, defects on tile boundaries are split and become invisible to the model.
3. **NMS at inference merge is mandatory.** Without it, defects in the overlap zone produce duplicate detections.
4. **Tile size should match model input size.** Resizing tiles up or down defeats the purpose of tiling in the first place.
5. **Negative tile balancing matters.** A dataset that's 95% negatives will train a model that predicts "nothing" everywhere. Cap the ratio.
