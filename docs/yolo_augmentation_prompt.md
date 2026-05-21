# YOLO Augmentation Config — Small Defect Detection on Tiled Images

## Context

I am training a YOLO model (WongKinYiu/Ultralytics) for **small defect detection** on high-resolution part images. The pipeline tiles source images into 640×640 patches to preserve pixel density (defects are only a few pixels wide and would be destroyed by naive resize).

The default YOLO augmentation pipeline is tuned for COCO-scale objects (30-200 px) and several augmentations actively destroy the fine pixel-level features needed for small defect detection. I need you to update the training config to use augmentation settings appropriate for this task.

## Required Augmentation Changes

Apply the following augmentation hyperparameters in the YOLO training config (`hyp.yaml` or equivalent, or as CLI/API args):

### Compositing augmentations — DISABLE

These combine multiple images and destroy pixel density / create unrealistic synthetic composites:

```yaml
mosaic: 0.0          # was 1.0 — combines 4 images into one, halves effective resolution
mixup: 0.0           # blends two images, creates ghost defects
copy_paste: 0.0      # pastes objects into random locations, unrealistic
close_mosaic: 20     # if mosaic is ever non-zero, disable it for last 20 epochs
```

### Geometric augmentations — REDUCE

Heavy scale/shear/perspective distorts defect geometry. Tiling already provides positional variance:

```yaml
scale: 0.1           # was 0.5 — large scale jitter shrinks already-tiny defects
translate: 0.1       # keep mild
shear: 0.0           # off — distorts defect shape
perspective: 0.0     # off — camera is fixed orthogonal in inspection setup
```

### Geometric augmentations — KEEP/ENABLE

These represent realistic variance:

```yaml
fliplr: 0.5          # keep — defects have no canonical horizontal direction
flipud: 0.5          # enable if part is rotationally/vertically symmetric; else 0.0
degrees: 180         # enable full rotation if part is rotationally symmetric (rings, circular parts)
                     # else keep low (e.g., 10) or 0.0
```

### Color augmentations — MINIMAL

Parts are near-grayscale; hue/saturation shifts are pointless. Keep brightness variance for lighting robustness:

```yaml
hsv_h: 0.0           # was 0.015 — no hue info on grayscale parts
hsv_s: 0.0           # was 0.7 — no saturation info
hsv_v: 0.3           # keep — production lighting varies
```

### Auto-augment / RandAugment

If the pipeline uses any stochastic augmentation policy:

```yaml
auto_augment: None   # disable RandAugment-style random policy combinations
```

## Full Config Block (Copy-Paste Ready)

```yaml
# Compositing — DISABLE
mosaic: 0.0
mixup: 0.0
copy_paste: 0.0
close_mosaic: 20

# Geometry — reduced
degrees: 180          # set to 0 if part is NOT rotationally symmetric
translate: 0.1
scale: 0.1
shear: 0.0
perspective: 0.0
fliplr: 0.5
flipud: 0.5           # set to 0.0 if part is NOT vertically symmetric

# Color — minimal for near-grayscale parts
hsv_h: 0.0
hsv_s: 0.0
hsv_v: 0.3

# Auto-augment
auto_augment: None
```

## Parameters That Depend on the Part

Two settings depend on part geometry — flag these in the UI or config so the user can set them:

1. **`degrees`**: Set to `180` if the part has rotational symmetry (rings, gears, circular components). Set to `0` or `10` if the part has a fixed orientation (e.g., a labeled component with text).
2. **`flipud`**: Set to `0.5` if the part is vertically symmetric. Set to `0.0` if not.

Default to the symmetric case (`degrees=180`, `flipud=0.5`) unless the user specifies otherwise — most defect inspection setups involve symmetric parts.

## Validation Step

After applying the config and starting training, the YOLO pipeline saves augmented batch samples to the run directory (`train_batch0.jpg`, `train_batch1.jpg`, etc.).

**Build a check into the pipeline** (or surface this in the UI):

- After the first epoch, display the saved `train_batch*.jpg` samples to the user
- Prompt: "Are the defects still clearly visible in the augmented samples? If not, reduce augmentation further."

This 30-second visual check is the highest-leverage sanity check on the aug config.

## Rationale Summary

There are two categories of augmentation:

1. **Realistic variance** (lighting, rotation on symmetric parts, position shifts) — these help generalization
2. **Synthetic composites** (mosaic, mixup, copy-paste, heavy scale/shear/perspective) — these create images that never occur in a fixed inspection setup, and for fine-detail detection they actively hurt

The defaults are biased toward category 2 because they're tuned for COCO. For this task, we want category 1 only.

## Do Not Change

These existing pipeline behaviors should remain untouched:

- Tiling logic (Stage A and Stage B)
- Model architecture / weights
- Optimizer, learning rate, epoch count, batch size (user-controlled)
- Image size (`imgsz=640` should match tile size)
- Dataset structure
