# YOLOv9 Training & Inference Platform

A comprehensive web-based platform for training YOLOv9 object detection models and running inference on videos.

## 🚀 Features

### Training Module
- **Dataset Management**: Upload and manage YOLO format datasets
- **Model Training**: Configure and train YOLOv9 models with custom hyperparameters
- **Real-time Monitoring**: Track training progress with live logs and progress bars
- **Model Export**: Export trained models to ONNX format

### Inference Module
- **Video Processing**: Upload videos and run object detection inference
- **Real-time Detection**: Process videos frame-by-frame with trained models
- **Statistics & Visualization**: View detection statistics and class distributions
- **Result Management**: Download processed videos with bounding boxes

## 📁 Project Structure

```
yolov9-trainer-v2/
├── app/
│   ├── __init__.py              # Flask app factory
│   ├── routes/                  # API endpoints (blueprints)
│   │   ├── main_routes.py       # Main page and GPU check
│   │   ├── dataset_routes.py    # Dataset upload/management
│   │   ├── training_routes.py   # Training control
│   │   ├── model_routes.py      # Model export/management
│   │   └── inference_routes.py  # Video inference
│   ├── services/                # Business logic
│   │   ├── dataset_service.py   # Dataset processing
│   │   ├── training_service.py  # Training management
│   │   ├── model_service.py     # Model operations
│   │   └── inference_service.py # Video inference logic
│   └── utils/                   # Helper functions
│       └── helpers.py           # Utility functions
├── static/
│   ├── css/
│   │   └── style.css           # Main stylesheet
│   ├── js/
│   │   ├── main.js             # Common utilities
│   │   ├── training.js         # Training tab logic
│   │   └── inference.js        # Inference tab logic
│   ├── videos/                 # Uploaded videos
│   └── results/                # Inference results
├── templates/
│   └── index.html              # Main HTML template
├── datasets/                    # Uploaded datasets
├── models/                      # Trained models
├── exports/                     # Exported models
├── yolov9/                      # WongKinYiu/yolov9 clone (gitignored; see "YOLOv9 backend")
├── run.py                       # Application entry point
└── requirements.txt             # Python dependencies
```

## YOLOv9 backend (required for training & inference)

This app does **not** bundle YOLOv9 in git. It runs training, validation, and inference by shelling into a local clone of the upstream repository.

| Item | Value |
|------|--------|
| **Repository** | [WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9) |
| **Clone URL** | `https://github.com/WongKinYiu/yolov9.git` |
| **Local path** | `./yolov9/` (listed in `.gitignore`) |
| **License** | [GPL-3.0](https://github.com/WongKinYiu/yolov9/blob/main/LICENSE.md) — comply with GPL if you distribute or modify combined work |

**Not used:** [WongKinYiu/YOLO](https://github.com/WongKinYiu/YOLO) (MIT). That repo is documented in `docs/PROJECT_PROMPT.md` for a separate future app; weights and checkpoints from this trainer are **not** interchangeable with the MIT repo.

### How it is installed

1. **Automatic (default):** On the first training run, if `./yolov9/` is missing, the app runs `git clone https://github.com/WongKinYiu/yolov9.git` into `./yolov9/` (see `app/services/training_service.py`).
2. **Manual (recommended for reproducibility):** Clone and optionally pin a commit before training:

```bash
git clone https://github.com/WongKinYiu/yolov9.git yolov9
cd yolov9
# Optional: pin a known-good revision (example from a local install)
git checkout 5b1ea9a8b3f0ffe4fe0e203ec6232d788bb3fcff
```

Download pretrained weights into the clone if you use them (e.g. place `gelan-c.pt` under `yolov9/` per upstream instructions).

### Training defaults wired in this app

Training invokes `yolov9/train.py` with working directory `./yolov9/`:

| Setting | Default |
|---------|---------|
| Model config | `models/detect/gelan-c.yaml` |
| Hyperparameters | `data/hyps/hyp.scratch-high.yaml` |
| Pretrained weights (UI default) | `gelan-c.pt` (must exist under `yolov9/`) |
| Output runs | `models/<experiment_name>/` (project root, not inside `yolov9/`) |

Validation uses `yolov9/val.py` via `app/yolov9_val_worker.py`. Image and video inference load the PyTorch checkpoint through modules under `yolov9/` (`utils`, `models`, etc.).

## 🛠️ Setup

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (optional, but recommended for faster training/inference)
- Git (required to clone `WongKinYiu/yolov9` on first train, or for manual setup above)

### Installation

1. **Clone or navigate to the project directory**:
```bash
cd yolov9-trainer-v2
```

2. **Create a virtual environment** (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Run the application**:
```bash
python run.py
```

5. **Open your browser** to:
```
http://localhost:5001
```

## 📖 Usage Guide

### Training Workflow

#### 1. Upload Dataset
- Click "Training" tab
- Upload a YOLO format dataset (.zip file)
- Dataset structure should be:
  ```
  dataset/
  ├── train/
  │   ├── images/
  │   └── labels/
  └── val/
      ├── images/
      └── labels/
  ```

#### 2. Configure Training
- Set model name for your experiment
- Select uploaded dataset
- Configure hyperparameters:
  - **Epochs**: Number of complete passes through the dataset
  - **Batch Size**: Number of images processed together (reduce if out of memory)
  - **Image Size**: Input image dimensions (must be multiple of 32)
  - **Patience**: Early stopping - training stops if no improvement for N epochs

#### 3. Start Training
- Click "Start Training"
- Monitor progress in real-time
- Training logs show epoch progress, loss values, and metrics

#### 4. Export Model
- After training, export to ONNX format for deployment

### Inference Workflow

#### 1. Upload Video
- Click "Inference" tab
- Upload a video file (MP4, AVI, MOV, MKV, WebM)
- View video information (resolution, FPS, duration)

#### 2. Select Model
- Choose a trained model from the dropdown
- Set confidence threshold (0-1):
  - **Lower** (0.1-0.3): More detections, may include false positives
  - **Medium** (0.3-0.5): Balanced
  - **Higher** (0.5-0.9): Fewer but more confident detections

#### 3. Run Inference
- Click "Run Inference"
- Wait for processing (can take several minutes for long videos)
- View results:
  - Detection statistics
  - Class distribution
  - Processed video with bounding boxes

#### 4. Download Results
- Download the processed video
- Results are saved with detection statistics

## 🧠 Key Concepts Explained

### Training Concepts

- **Epoch**: One complete pass through the entire training dataset
- **Batch Size**: Number of images processed together before updating model weights
- **Early Stopping**: Automatically stop training if validation performance doesn't improve
- **Confidence Threshold**: Minimum score (0-1) for accepting a detection as valid

### Inference Concepts

- **Inference**: Using a trained model to make predictions on new data
- **FPS (Frames Per Second)**: Video processing speed - important for real-time applications
- **Bounding Box**: Rectangle drawn around detected objects
- **NMS (Non-Maximum Suppression)**: Removes duplicate/overlapping detections
- **IoU (Intersection over Union)**: Measure of overlap between bounding boxes

## 🎯 Architecture Highlights

### Modular Design
The application uses a **modular architecture** with clear separation of concerns:

- **Routes (Controllers)**: Handle HTTP requests and responses
- **Services (Business Logic)**: Implement core functionality
- **Utilities**: Shared helper functions

### Blueprint Pattern
Flask **blueprints** organize routes into logical modules, making the codebase scalable and maintainable.

### Async Processing
Training and inference run in **background threads** to prevent blocking the web interface.

## 🔧 Configuration

### GPU Settings
The app automatically detects CUDA-capable GPUs. Training and inference will use GPU if available, otherwise fall back to CPU.

### File Size Limits
Maximum upload size is set to 2GB. Modify in `app/__init__.py`:
```python
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024 * 1024
```

## 🐛 Troubleshooting

### Out of Memory Errors
- Reduce batch size
- Reduce image size
- Use a smaller model variant

### Slow Inference
- Ensure GPU is available and being used
- Reduce video resolution
- Process shorter video clips

### Dataset Upload Errors
- Verify YOLO format structure
- Check that images and labels match
- Ensure data.yaml is included or will be auto-generated

## 📝 License

- **This Flask app:** See repository license (if present at root).
- **YOLOv9 backend:** [WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9) is **GPL-3.0**. Training/inference in this project depends on that clone; ensure your use and distribution comply with GPL-3.0.

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

## 📧 Support

For questions or issues, please create an issue in the repository.
