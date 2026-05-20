# Project Prompt: YOLO Vision Platform (MIT / WongKinYiu/YOLO)

## One-line goal

Build a **new** Flask web app for **training, validating, exporting, and running inference** with **YOLOv9**, using **only** the MIT-licensed official repo [WongKinYiu/YOLO](https://github.com/WongKinYiu/YOLO). Do **not** use [WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9) (GPL). Do **not** fork or modify the existing `yolov9-trainer-v2` project — treat it as a **reference for UX and features only**.

---

## Why this exists

- **License:** MIT backend allows commercial/proprietary use without GPL copyleft on the training stack.
- **Clean slate:** Avoid legacy coupling to `train.py`, `val.py`, `export.py`, `utils.general`, `gelan-c.yaml`, etc.
- **Reference app:** An existing GPL-based trainer (`yolov9-trainer-v2`) defines the product surface area; replicate behavior, not code.

---

## Backend: MIT YOLO (mandatory)

| Item | Requirement |
|------|-------------|
| Repo | `https://github.com/WongKinYiu/YOLO` |
| Install | `pip install git+https://github.com/WongKinYiu/YOLO.git` **or** git submodule / clone into `vendor/yolo/` |
| Entry point | `python yolo/lazy.py` with Hydra-style overrides (see repo README and `docs/HOWTO.md`) |
| Training | `python yolo/lazy.py task=train model=v9-c dataset=<name> device=cuda ...` |
| Validation | `python yolo/lazy.py task=validation model=v9-c dataset=<name> ...` |
| Inference | `python yolo/lazy.py task=inference model=v9-c task.data.source=<path> task.nms.min_confidence=0.25 ...` |
| Export / deploy | Use MIT repo paths: `task.fast_inference=onnx` / deploy tooling under `yolo/tools` — **not** GPL `export.py` |
| Models | `v9-c`, `v9-s`, `v9-m`, etc. — **not** `gelan-c` / `gelan-c.pt` |
| Config | Dataset configs under `yolo/config/dataset/`; model configs under `yolo/config/model/` |
| WIP notice | README says the project is WIP; design an **adapter layer** so MIT API changes don't break the whole app |

### Adapter layer (required)

Create `app/backends/yolo_mit/` that wraps the MIT package:

- `ensure_installed()` — verify import / clone / pip install on first run
- `build_dataset_config(uploaded_dataset_path) -> Path` — write or symlink a Hydra dataset YAML pointing at user data
- `start_training(run_config) -> subprocess` — spawn `yolo/lazy.py task=train` with correct cwd and env
- `stop_training(process)` — terminate subprocess tree safely
- `parse_training_logs(stream) -> {epoch, total_epochs, progress, metrics}` — map MIT log format to UI fields
- `run_validation(...)` — `task=validation`, return P/R/mAP in a stable JSON shape
- `export_model(...)` — ONNX/deploy per MIT docs
- `load_detector_for_inference(weights_path)` — Python API or subprocess inference; **no** imports from GPL `utils.general`

**Never** shell out to GPL `train.py` / `val.py` / `export.py`.

---

## Tech stack

| Layer | Choice |
|-------|--------|
| Web | Flask 3.x, app factory, blueprints |
| Frontend | Single-page feel: `templates/index.html` + vanilla JS (`main.js`, `training.js`, `inference.js`, `image-test.js`) + modern CSS (sidebar, cards, dark-friendly) |
| CV / ML | PyTorch, OpenCV, ONNX Runtime — versions compatible with WongKinYiu/YOLO `requirements.txt` |
| Jobs | Background threads + subprocess for train/val; optional later: Celery |
| Storage | Local filesystem (no DB v1) |
| Port | `5001` default |

---

## Directory layout

```
yolo-vision-platform-mit/
├── app/
│   ├── __init__.py              # create_app(), config, blueprint registration
│   ├── backends/
│   │   └── yolo_mit/            # MIT repo adapter ONLY
│   ├── routes/
│   │   ├── main_routes.py
│   │   ├── dataset_routes.py
│   │   ├── training_routes.py
│   │   ├── model_routes.py
│   │   └── inference_routes.py
│   ├── services/                # business logic; routes stay thin
│   │   ├── dataset_service.py
│   │   ├── training_service.py
│   │   ├── model_service.py
│   │   ├── metrics_service.py
│   │   └── inference_service.py
│   └── utils/
│       └── helpers.py
├── templates/index.html
├── static/{css,js,videos,results}/
├── datasets/                    # uploaded YOLO datasets
├── models/                      # training run outputs
├── exports/                     # ONNX etc.
├── vendor/yolo/                 # optional: cloned MIT repo
├── run.py
├── requirements.txt
├── README.md
└── .gitignore                   # vendor/, datasets/, models/, venv/
```

---

## Feature parity (match reference app)

### Tab 1 — Training

1. **Dataset upload** (`.zip`)
   - Expected layout: `train/images`, `train/labels`, `val/images`, `val/labels` (nested roots auto-detected)
   - Auto-generate class list / `nc` from labels if `data.yaml` missing
   - Show summary: class count, train/val/test image counts, class names
   - List datasets under `datasets/`

2. **Training config**
   - Run name (experiment id)
   - Dataset selector
   - Hyperparameters: `epochs`, `batch_size`, `img_size` (multiple of 32), `patience` (early stop)
   - Model variant: dropdown `v9-s` / `v9-m` / `v9-c` (map to MIT `model=`)
   - Device: auto `cuda` if available else `cpu`
   - Optional: pretrained weights toggle (`weight=True/False` per MIT CLI)

3. **Training execution**
   - `POST /api/train` starts background job (one training at a time)
   - `GET /api/training-status` polled every ~2s: status, epoch progress, log tail
   - `POST /api/stop-training` kills subprocess
   - Persist `train_config.json` per run under `models/<run_name>/`

4. **Progress UI**
   - Progress bar with epoch fraction
   - Scrollable log console

5. **Trained models list**
   - List runs with `best` / `last` weights paths
   - Actions: **Export ONNX**, **View metrics**

### Tab 2 — Video inference (sidebar: **Inference**)

**Purpose:** Run a trained detector over every frame of an uploaded video; show an annotated MP4 plus aggregate stats.

**Page layout** (`#inferenceTab`, CSS class `view-grid` — two columns on desktop, stacks on narrow screens):

| Card | Width | Contents |
|------|-------|----------|
| Video Source | normal | Existing-video dropdown **or** upload dropzone |
| Inference | normal | Model select, confidence, **Run inference** button |
| Detection Output | `card-wide` (full row) | Progress callout + results panel |
| Previous Results | `card-wide` | Scrollable history list |

**User flow (in order):**

1. **Choose video** — either:
   - Select from **Existing video** (`#existingVideoSelect`, filled by `GET /api/list-videos` on tab show), **or**
   - Click dropzone → file input `#videoFile` → `POST /api/upload-video` (multipart `video`).
2. After a video is selected, show **Video Information** block (`#videoInfo`): filename, resolution, FPS, duration, frame count. Enable **Run inference** (`#runInferenceBtn`, was disabled until a video exists).
3. Pick **Trained model** (`#inferenceModelPath`, options from `GET /api/list-models` — same populate logic as training tab) and **Confidence threshold** (`#inferenceConfThres`, number `0.05` step, default `0.25`, range `0–1`). Show a short info callout explaining lower = more detections, higher = stricter.
4. Click **Run inference** → `POST /api/run-inference` JSON `{ video_filename, model_path, conf_threshold }`. While running:
   - Show `#inferenceProgress` with status text (“Running inference… This may take a while.”).
   - Disable the run button.
5. On success, render **Detection Output** into `#inferenceResults` (see visual spec below) and refresh **Previous Results** via `GET /api/list-results`.

**Detection Output visual spec** (class `.detection-results`):

- **Left column** (`.detection-results-visual`):
  - HTML5 `<video class="video-preview" controls>` with annotated result (`output_video` path, e.g. `static/results/…mp4`).
  - Green **Download Result Video** button → `GET /api/download-result/<filename>`.
- **Right column** (`.detection-results-aside`):
  - **Stats strip** — four chips: Total detections, Frames, Avg / frame, Video FPS.
  - **Class distribution** — `<ul>` of class id → count (sorted by class id). Empty state: “No detections by class”.

**Previous Results list** (`#resultsList`, `<li class="result-item">` per entry):

- Title: filename; subtitle: size (MB); one line: `N frames | M detections | FPS` from saved `stats.json`.
- Actions: **View** (re-renders the same detection-results block in the output card) and **Download**.

**Empty / error states:**

- No results yet: single list item with helper text (“Upload a video and run inference!”).
- Upload/inference errors: `alert()` with message; hide or reset `#videoInfo` on failed upload.

---

### Tab 3 — Image test (sidebar: **Image Test**)

**Purpose:** Quick still-image checks — one photo or many — without processing a full video.

**Page layout** (`#imageTestTab`, same `view-grid` pattern):

| Card | Contents |
|------|----------|
| Image Source | Mode toggle + upload + pre-run preview |
| Detection | Model select, confidence, **Run detection** |
| Detection Output | Progress, results area, empty state |

**Mode toggle** — segmented control (radio `name="imageTestMode"`):

- **Single image** (`value="single"`, default): one file input `#imageFile`, dropzone “Click to upload an image” (JPG, PNG, BMP, WebP).
- **Batch** (`value="batch"`): `#imageBatchFiles` with `multiple`. Only one pane visible; toggle via `hidden` on `.mode-pane-single` / `.mode-pane-batch`.

**Pre-run preview (before API call):**

- **Single:** After file pick, show `#imagePreviewWrap` with thumbnail `#imagePreview` and meta line (`filename (KB)`).
- **Batch:** Show `#batchPreviewWrap` with count (`#batchCount`, e.g. “12 images”) and `#batchPreviewGrid` — up to **24** thumbnails (`.batch-thumb` + truncated filename); if more than 24, a “+N” tile.

**Run button gating:** `#runImageTestBtn` stays **disabled** until both a model is selected (`#testModelPath`) and at least one file is chosen (mode-aware).

**User flow — single:**

1. Upload image → preview appears.
2. Select model + confidence (`#imageTestConfThres`, same semantics as video tab).
3. **Run detection** → `POST /api/test-image` multipart: `image`, `model_path`, `conf_threshold`.
4. Hide `#imageTestEmpty`; show progress callout (“Running detection…”).
5. On success, inject result HTML into `#imageTestResults` (see below).

**User flow — batch:**

1. Select multiple images → thumbnail grid.
2. **Run detection** → `POST /api/test-images-batch` multipart: repeated field `images` (one file per part), plus `model_path`, `conf_threshold`.
3. Status: “Processing N image(s)…”.
4. On success, render **batch results grid** (not a zip download in v1 — gallery in the page).

**Single-result visual spec** (`.detection-results.detection-results--imagetest`):

- Large hero image: `data:image/jpeg;base64,{image_base64}` (annotated JPEG from server).
- Collapsible `<details class="imagetest-meta">`:
  - Summary: “`N` detection(s) · class breakdown (optional)”.
  - Body: compact per-class counts as `classId:count` joined by ` · ` (keys from `stats.class_counts`).

**Batch-result visual spec** (`.batch-results` → `.batch-results-grid`):

- One **tile** per image (`.batch-result-tile`):
  - Success: thumbnail (base64 JPEG), filename, “**N** detection(s)”.
  - Failure: filename + error text only (no image).
- Section title: “Batch summary”.

**Empty state:** `#imageTestEmpty` — icon + “No detection run yet. Upload an image (or batch) and pick a model to begin.” Hidden while progress is shown or after results render.

**Shared callout on Detection card:** Explain that **Single** shows one annotated image inline; **Batch** shows a grid with per-image counts.

---

### Tab 4 — Live inference / webcam (sidebar: **Live Inference**)

**Purpose:** Real-time-ish detection from the device camera; server runs the model on JPEG frames (not in-browser ML).

**Page layout** (`#liveInferenceTab`):

| Card | Contents |
|------|----------|
| Camera Preview | Live `<video id="liveVideo">` (muted, autoplay, playsinline) inside `.live-camera-wrap` with “preview” badge |
| Live Detection | Model, confidence, status callout, last-frame hint, Start / Stop |
| Annotated Output (`card-wide`) | Latest server-returned frame or empty state |

**User flow:**

1. Select model (`#liveInferenceModelPath`) and confidence (`#liveInferenceConfThres`).
2. **Start camera** (`#liveStartBtn`) → `navigator.mediaDevices.getUserMedia` (ideal 960×540, `facingMode: environment` on mobile). Pipe stream to `#liveVideo`. Disable start; enable **Stop** (`#liveStopBtn`).
3. Client timer (~**180 ms**) calls `captureAndSendLiveFrame()`:
   - Skip if already waiting on server (`livePendingFrame`) or camera off.
   - Draw current video frame to offscreen canvas; **scale longest side to 640 px** (keep aspect).
   - Export JPEG blob (~quality 0.82) → `POST /api/inference-frame` multipart: `frame`, `model_path`, `conf_threshold`.
4. On success (`image_base64` + `stats`): show `#liveAnnotatedPreview` (base64 JPEG), hide `#liveAnnotatedEmpty`. Update `#liveLastStats`: “Last processed frame — N detection(s).”
5. **Stop** — clear interval, stop MediaStream tracks, clear video `srcObject`, hide annotated image, restore empty state, re-enable Start.
6. **Leaving the tab** — any sidebar click to another tab must call `stopLiveInference()` so the camera is released.

**Status copy:**

- Idle: “Press start to capture from the webcam. Each frame runs through the detector on the server (rate-limited).”
- Running: “Camera on — frames are analyzed on the server (about every 180 ms while not busy).”
- Stopped: “Camera stopped.”

**Rate limiting (client-side v1):** One in-flight request at a time (`livePendingFrame`); ~5–6 FPS max regardless of GPU. Optional server-side throttle later; do not queue unbounded frames.

**Annotated output:** Same bounding-box style as image test (class name + confidence label on boxes). No history list in v1 — only the latest frame.

---

### Inference API response shapes (stable for UI)

All image/frame endpoints share the **same success body** so `live-inference.js` can reuse `test-image` rendering logic:

```json
{
  "success": true,
  "image_base64": "<jpeg bytes, no data: prefix>",
  "stats": {
    "total_detections": 3,
    "class_counts": { "0": 2, "1": 1 },
    "detections": [
      { "class_id": 0, "confidence": 0.91, "xyxy": [10, 20, 100, 120] }
    ]
  }
}
```

Use **human-readable class names** in drawn labels when the checkpoint exposes `names`; otherwise show numeric class id.

**`POST /api/run-inference` success:**

```json
{
  "success": true,
  "output_video": "static/results/inference_20250101_120000.mp4",
  "stats": {
    "total_frames": 900,
    "total_detections": 1200,
    "avg_detections_per_frame": 1.33,
    "class_counts": { "0": 800, "1": 400 },
    "video_duration": 30.0,
    "resolution": "1920x1080",
    "fps": 30.0
  }
}
```

Persist sibling `output_video` → `.json` with the same `stats` object for **Previous Results**.

**`POST /api/test-images-batch` success:**

```json
{
  "success": true,
  "results": [
    {
      "filename": "img1.jpg",
      "success": true,
      "image_base64": "...",
      "stats": { "total_detections": 2, "class_counts": {}, "detections": [] }
    },
    {
      "filename": "bad.gif",
      "success": false,
      "error": "Unsupported image type"
    }
  ]
}
```

**Errors:** `{ "success": false, "error": "..." }` with appropriate HTTP status (`400` validation, `404` missing model/video, `500` inference failure).

---

### Shared inference UI patterns

- **Sidebar nav:** Training → **Inference** → **Image Test** → **Live Inference**; top bar title updates per tab.
- **Model dropdowns:** Populated once from `GET /api/list-models`; prefer `best` weights path per run. All three inference tabs use the same list (element ids: `inferenceModelPath`, `testModelPath`, `liveInferenceModelPath` — centralize populate in `main.js`).
- **Confidence:** Default `0.25`, step `0.05`, hint text identical across tabs.
- **Drawing style:** BGR boxes in cyan/yellow tone `(0, 220, 255)`, label `"{class_name} {conf:.2f}"` above or below box depending on space; line width scales slightly with image size.
- **Checkpoints:** UI note — “Models trained in this app only” (MIT `.pt` / exported `.onnx`; not GPL yolov9 weights).
- **JS modules:** `inference.js` (video), `image-test.js` (still + batch), `live-inference.js` (webcam); load on `index.html` after `main.js`.
- **CSS:** Reuse `.card`, `.dropzone`, `.callout`, `.detection-results`, `.empty-state`, `.batch-results-grid`, `.live-webcam-video`, `.live-annotated-preview` from reference `static/css/style.css`.

### System

- `GET /api/check-gpu` — CUDA available, device name, memory if possible
- Top bar GPU pill (live on load)

### Model metrics (modal)

- `GET /api/model-metrics/<run_name>` — training curves from MIT logs (CSV/JSON if emitted) + cached validation
- `POST /api/model-metrics/<run_name>/validate` — run `task=validation`, cache `validation_metrics.json`:

```json
{
  "mean": { "precision", "recall", "mAP50", "mAP50_95" },
  "per_class": [{ "class": "...", "mAP50_95": 0.0 }],
  "num_classes": 0
}
```

### Export

- `POST /api/export-model` — `{ model_path, format: "onnx" }` via MIT export path
- `GET /api/download/<filename>` from `exports/`

---

## REST API contract

All JSON APIs under `/api` unless noted.

| Method | Path | Body / params | Response |
|--------|------|---------------|----------|
| GET | `/` | — | HTML shell |
| GET | `/api/check-gpu` | — | `{ available, device, name?, memory? }` |
| POST | `/api/upload-dataset` | multipart `dataset`, `name` | `{ success, path, stats }` |
| GET | `/api/list-datasets` | — | `[{ name, path, stats }]` |
| POST | `/api/train` | JSON see below | `{ success, model_name, config }` |
| GET | `/api/training-status` | — | `{ status, progress, current_epoch, total_epochs, logs[] }` |
| POST | `/api/stop-training` | — | `{ success, message }` |
| GET | `/api/list-models` | — | `[{ name, path, best_weights, last_weights, config }]` |
| POST | `/api/export-model` | `{ model_path, format }` | `{ export_path, ... }` |
| GET | `/api/model-metrics/<run>` | — | metrics payload |
| POST | `/api/model-metrics/<run>/validate` | optional `{ device, batch_size, imgsz }` | validation JSON |
| POST | `/api/upload-video` | multipart `video` | `{ filename, info }` |
| GET | `/api/list-videos` | — | list |
| POST | `/api/run-inference` | `{ video_filename, model_path, conf_threshold }` | result + stats |
| GET | `/api/list-results` | — | list |
| GET | `/api/download-result/<filename>` | — | file |
| POST | `/api/test-image` | multipart | annotated result |
| POST | `/api/test-images-batch` | multipart | batch result |
| POST | `/api/inference-frame` | JSON/frame | frame result |
| GET | `/api/download/<filename>` | — | export file |

**`POST /api/train` body example:**

```json
{
  "dataset_path": "datasets/my_dataset",
  "model_name": "experiment_1",
  "model_variant": "v9-c",
  "epochs": 100,
  "batch_size": 16,
  "img_size": 640,
  "patience": 50,
  "device": "0",
  "pretrained": true
}
```

---

## Dataset → MIT config mapping

When user uploads YOLO data:

1. Resolve root (`train/images`, etc.).
2. Write `datasets/<name>/data.yaml` (Ultralytics-style paths) **for your app's bookkeeping**.
3. Generate `yolo/config/dataset/<name>.yaml` (or runtime override file) with paths MIT expects — follow MIT `toy` / `dev` dataset examples.
4. On train, pass `dataset=<name>` to `lazy.py`.

Document the exact YAML schema in `README.md` after verifying against cloned MIT repo.

---

## Inference implementation notes

- Prefer **MIT inference API** (`task=inference`) or load checkpoint through MIT model loader — do not copy GPL `letterbox` / `non_max_suppression` from old repo unless MIT package exposes equivalent utilities under MIT license.
- Support `.pt` from MIT training runs and `.onnx` from MIT export.
- Checkpoint format is **not** compatible with GPL `yolov9` weights — document clearly in UI: *"Models trained in this app only."*

---

## UI / UX requirements

- Replicate reference app layout: **sidebar** (Training, Inference, Image Test, Live Inference), **top bar** with page title + GPU status.
- Modern card-based forms, dropzones, empty states, metrics modal.
- **Inference tabs:** Follow the detailed layouts, user flows, DOM ids, and response JSON in **Tab 2–4** and **Inference API response shapes** above (match reference `templates/index.html` + `static/js/{inference,image-test,live-inference}.js`).
- Branding: **"YOLO Vision"** or **"YOLOv9 MIT Platform"** — avoid implying GPL repo.
- Responsive enough for 1280px+ desktop (mobile optional v1); `view-grid` collapses to one column below ~900px.

---

## Non-goals (v1)

- Multi-user auth
- Distributed multi-GPU training
- Database / job queue (design hooks OK, don't require)
- Segmentation / panoptic (detection only unless MIT config makes it trivial)
- GPL weight conversion tool

---

## Acceptance criteria

1. Fresh clone → `pip install -r requirements.txt` → `python run.py` → UI at `http://localhost:5001`.
2. Upload a small YOLO dataset → train 1–2 epochs on CPU or GPU → run folder under `models/`.
3. Run validation → cached metrics JSON + modal displays mAP.
4. Export ONNX → file in `exports/`.
5. Run video inference → annotated MP4 + stats.
6. Single + batch image test work.
7. Webcam frame endpoint works with throttling.
8. **No** GPL `yolov9` repo in tree or git history.
9. README states **MIT license** for backend and links WongKinYiu/YOLO.

---

## Implementation order

1. Scaffold Flask app + config paths + GPU check
2. MIT adapter: install check + dataset config writer
3. Training subprocess + status polling + stop
4. Dataset upload service
5. Model list + metrics + validation
6. Export ONNX
7. Inference (video → image → webcam)
8. Frontend tabs wired to APIs
9. README + sample dataset instructions

---

## Reference only (do not copy code)

Existing GPL trainer at `yolov9-trainer-v2` demonstrates:

- Flask blueprint split (`dataset`, `training`, `model`, `inference`, `main`)
- Thread + subprocess training pattern
- `prepare_data_yaml_for_training()` path-fix logic (reimplement for MIT paths)
- Metrics modal and export buttons in `static/js/main.js`

Use it for **behavior and API shape**, not for imports or GPL subprocess commands.

---

## Legal / docs

- README: "Training powered by [WongKinYiu/YOLO](https://github.com/WongKinYiu/YOLO) (MIT)."
- Do not bundle GPL yolov9.
- Note MIT repo WIP status; pin a git commit SHA in `requirements.txt` or `vendor/yolo` for reproducibility.

---

## Suggested first message to the coding agent

> Create the project `yolo-vision-platform-mit` from scratch following this spec. Start with `app/backends/yolo_mit/` and prove training works on a tiny dummy dataset before building the full UI. Pin WongKinYiu/YOLO to a specific commit. Match API routes to the table. Do not use WongKinYiu/yolov9 or any GPL code.
