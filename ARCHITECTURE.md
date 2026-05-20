# YOLOv9 Training Platform - Project Overview

## 🎯 What Changed?

### From Monolithic to Modular

**Before**: Everything in 2 files
- `app.py` (500+ lines) - all backend logic
- `index.html` (500+ lines) - all frontend code

**After**: Organized into 20+ focused files
- Clear separation of concerns
- Easy to maintain and extend
- Professional project structure

## 🏗️ Architecture Overview

### Backend Structure (Flask)

```
app/
├── __init__.py                 # App factory - creates and configures Flask app
├── routes/                     # HTTP endpoints (what URLs do)
│   ├── main_routes.py         # Home page, GPU check
│   ├── dataset_routes.py      # /api/upload-dataset, /api/list-datasets
│   ├── training_routes.py     # /api/train, /api/training-status
│   ├── model_routes.py        # /api/export-model, /api/list-models
│   └── inference_routes.py    # /api/run-inference (NEW!)
├── services/                   # Business logic (how things work)
│   ├── dataset_service.py     # Upload, extract, validate datasets
│   ├── training_service.py    # Start, monitor, stop training
│   ├── model_service.py       # Export, list models
│   └── inference_service.py   # Video processing (NEW!)
└── utils/
    └── helpers.py              # Shared utility functions
```

### Frontend Structure (HTML/CSS/JS)

```
templates/
└── index.html                  # Main template with tabs

static/
├── css/
│   └── style.css              # All styling
└── js/
    ├── main.js                # Common: GPU check, dataset/model loading
    ├── training.js            # Training tab: start, monitor, stop
    └── inference.js           # Inference tab: upload, process (NEW!)
```

## 🔄 Request Flow Examples

### Example 1: Upload Dataset

```
User clicks upload → Frontend (main.js)
    │
    ├─→ handleDatasetUpload()
    │   └─→ POST /api/upload-dataset
    │
    └─→ Backend (dataset_routes.py)
        └─→ upload_dataset()
            └─→ Service (dataset_service.py)
                ├─→ Extract ZIP
                ├─→ Validate structure
                ├─→ Create data.yaml
                └─→ Return stats
```

### Example 2: Start Training

```
User configures & clicks train → Frontend (training.js)
    │
    ├─→ startTraining()
    │   └─→ POST /api/train
    │
    └─→ Backend (training_routes.py)
        └─→ train_model()
            └─→ Service (training_service.py)
                ├─→ Validate dataset
                ├─→ Build command
                ├─→ Start background thread
                └─→ Monitor progress
                
Frontend polls /api/training-status every 2 seconds
```

### Example 3: Run Inference (NEW!)

```
User uploads video & clicks run → Frontend (inference.js)
    │
    ├─→ handleVideoUpload()
    │   └─→ POST /api/upload-video → Save video
    │
    ├─→ runInference()
    │   └─→ POST /api/run-inference
    │
    └─→ Backend (inference_routes.py)
        └─→ run_inference()
            └─→ Service (inference_service.py)
                ├─→ Load model
                ├─→ Open video
                ├─→ Process frame-by-frame
                │   ├─→ Resize to 640x640
                │   ├─→ Run detection
                │   ├─→ Apply NMS
                │   └─→ Draw boxes
                ├─→ Save result video
                └─→ Return statistics
```

## 📦 Key Modules Explained

### 1. Flask Blueprints (Routes)

**What are blueprints?**
Blueprints are Flask's way of organizing routes into modules. Instead of one giant file with all routes, we split them logically.

**Example:**
```python
# routes/training_routes.py
from flask import Blueprint

bp = Blueprint('training', __name__, url_prefix='/api')

@bp.route('/train', methods=['POST'])
def train_model():
    # Training logic
    pass
```

This creates `/api/train` endpoint.

### 2. Service Layer

**Why separate services?**
Services contain the **business logic** - the actual work. Routes just handle HTTP, services do the heavy lifting.

**Benefits:**
- Reusable: Can use same logic from different routes
- Testable: Easy to test without HTTP
- Clean: Routes stay simple

**Example:**
```python
# services/training_service.py
def start_training(dataset_path, model_name, hyperparams, ...):
    # 1. Validate inputs
    # 2. Build training command
    # 3. Start background process
    # 4. Return status
    return success, message, config
```

### 3. Background Processing

**Challenge:** Training takes hours. Can't block the web server!

**Solution:** Threading
```python
training_thread = threading.Thread(
    target=run_training_thread,
    args=(train_cmd, yolov9_path),
    daemon=True  # Dies when main program exits
)
training_thread.start()
```

Frontend polls `/api/training-status` to get updates.

## 🆕 New Inference Pipeline

### How Video Inference Works

1. **Upload Video**
   - Save to `static/videos/`
   - Extract metadata (resolution, FPS, frame count)

2. **Load Model**
   - Load trained YOLOv9 weights
   - Move to GPU if available

3. **Process Video**
   ```python
   for each frame:
       - Resize to 640x640 (model input size)
       - Convert BGR → RGB
       - Normalize to [0, 1]
       - Run inference
       - Apply NMS (remove duplicates)
       - Scale boxes back to original size
       - Draw bounding boxes
       - Write frame to output
   ```

4. **Save Results**
   - Output video with detections
   - Statistics JSON file
   - Available for download

### Key Inference Concepts

**NMS (Non-Maximum Suppression)**
- Problem: Model might detect same object multiple times
- Solution: Keep only the best detection, remove overlaps
- Uses IoU (Intersection over Union) to measure overlap

**Confidence Threshold**
- Each detection has a score (0-1)
- Threshold filters out low-confidence detections
- Lower = more detections (but may be wrong)
- Higher = fewer detections (but more accurate)

**Coordinate Scaling**
- Model works on 640x640 images
- Original video might be 1920x1080
- Must scale box coordinates back to original size

## 🎨 Frontend Organization

### Tab System

Uses vanilla JavaScript for tab switching:
```javascript
function setupTabs() {
    // Click tab button → show that content, hide others
    tabButtons.forEach(button => {
        button.addEventListener('click', () => {
            // Remove 'active' from all
            // Add 'active' to clicked
        });
    });
}
```

### Async Operations

All API calls use `async/await`:
```javascript
async function loadDatasets() {
    const response = await fetch('/api/list-datasets');
    const datasets = await response.json();
    // Update UI with datasets
}
```

## 🚀 Running the App

### Development

```bash
python run.py
```

Opens at `http://localhost:5001`

### Production (Future)

Would use:
- Gunicorn (production WSGI server)
- Nginx (reverse proxy)
- Docker (containerization)

## 📈 Scaling Considerations

### Current Limitations
- Single machine
- One training at a time
- In-memory state (lost on restart)

### Future Improvements
1. **Database**: PostgreSQL for storing training history
2. **Queue System**: Celery/Redis for job queue
3. **Multi-GPU**: Distributed training
4. **Cloud Storage**: S3 for videos/models
5. **WebSockets**: Real-time progress without polling

## 🔍 Debugging Tips

### Check Logs
```bash
# Training logs
tail -f models/experiment_1/train.log

# Flask logs
# Terminal where you ran `python run.py`
```

### Common Issues

**Import Errors**
- Check `__init__.py` files exist in all packages
- Verify imports match actual file structure

**Route Not Found**
- Check blueprint is registered in `app/__init__.py`
- Verify URL matches route definition

**Training Doesn't Start**
- Check YOLOV9 repo was cloned
- Verify dataset path and structure
- Check GPU availability

**Inference Fails**
- Verify model file exists
- Check video codec compatibility
- Monitor GPU memory usage

## 🎓 Learning Path

To fully understand this project:

1. **Flask Basics**
   - Routes, request/response
   - Templates, static files
   - Blueprints

2. **Python Threading**
   - Background tasks
   - Thread safety
   - Daemon threads

3. **Computer Vision**
   - Object detection basics
   - YOLO architecture
   - NMS, IoU concepts

4. **Frontend**
   - Async JavaScript
   - DOM manipulation
   - Fetch API

## 📚 Resources

- [Flask Documentation](https://flask.palletsprojects.com/)
- [YOLOv9 Paper](https://arxiv.org/abs/2402.13616)
- [OpenCV Python Tutorial](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)

---

This architecture is **production-ready** for small to medium scale deployments and provides a solid foundation for adding more features!
