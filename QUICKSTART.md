# 🚀 Quick Start Guide

## Overview

Your YOLOv9 trainer has been completely refactored into a **professional, scalable architecture**!

### What's New?

✅ **Modular Architecture** - Code organized into logical components  
✅ **Inference Pipeline** - NEW! Run detection on videos  
✅ **Clean Separation** - Routes, Services, Utilities properly separated  
✅ **Professional Structure** - Industry-standard Flask patterns  
✅ **Easy to Extend** - Add new features without touching existing code  

## 📁 Project Structure

```
yolov9-trainer-refactored/
├── app/                    # Backend application
│   ├── routes/            # API endpoints (blueprints)
│   ├── services/          # Business logic
│   └── utils/             # Helper functions
├── static/                # Frontend assets
│   ├── css/              # Stylesheets
│   └── js/               # JavaScript modules
├── templates/            # HTML templates
├── datasets/             # Uploaded datasets
├── models/               # Trained models
├── run.py               # Start the app!
└── requirements.txt     # Python dependencies
```

## ⚡ Quick Start

### 1. Setup (First Time Only)

```bash
# Navigate to project
cd yolov9-trainer-refactored

# Create virtual environment
python -m venv venv

# Activate it
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the App

```bash
python run.py
```

Open browser to: **http://localhost:5001**

## 🎯 Using the Platform

### Training Tab (Existing - Improved!)

1. **Upload Dataset**
   - Click upload area
   - Select your YOLO format .zip file
   - Name your dataset
   
2. **Configure Training**
   - Set model name
   - Choose dataset
   - Adjust hyperparameters:
     - Epochs: 100 (default)
     - Batch Size: 16 (reduce if out of memory)
     - Image Size: 640 (standard)
     
3. **Start Training**
   - Click "Start Training"
   - Watch progress in real-time
   - Training logs update automatically
   
4. **Export Model**
   - After training completes
   - Export to ONNX format

### Inference Tab (NEW! 🎉)

1. **Upload Video**
   - Click upload area
   - Select video file (MP4, AVI, MOV, MKV)
   - View video information
   
2. **Select Model**
   - Choose a trained model
   - Set confidence threshold (0.25 recommended)
     - Lower (0.1-0.3): More detections
     - Higher (0.5-0.9): Fewer, more confident
     
3. **Run Inference**
   - Click "Run Inference"
   - Wait for processing
   - View results:
     - Detection statistics
     - Class distribution
     - Processed video with boxes
     
4. **Download Results**
   - Download processed video
   - JSON file with statistics included

## 🔑 Key Improvements

### Before vs After

| Aspect | Before | After |
|--------|--------|-------|
| Files | 2 giant files | 20+ focused files |
| Structure | Monolithic | Modular with blueprints |
| Frontend | Inline HTML/CSS/JS | Separated files |
| Features | Training only | Training + Inference |
| Maintainability | Hard to modify | Easy to extend |
| Scalability | Limited | Production-ready |

### Architecture Highlights

**Blueprints** - Flask's way of organizing routes into modules  
**Services** - Business logic separated from HTTP handling  
**Background Processing** - Training/inference don't block the server  
**Async Frontend** - Smooth user experience with async operations  

## 📚 Documentation

- **README.md** - Complete setup and usage guide
- **ARCHITECTURE.md** - Detailed architecture explanation
- **This file** - Quick start reference

## 🔧 Troubleshooting

### Port Already in Use

```bash
# Change port in run.py (line 27)
app.run(debug=True, host='0.0.0.0', port=5001)
# Change 5001 to something else like 5002
```

### Import Errors

Make sure you're in the project root directory:
```bash
pwd  # Should show: /path/to/yolov9-trainer-refactored
```

### Out of Memory During Training/Inference

- Reduce batch size (training)
- Use smaller video resolution (inference)
- Close other GPU-using applications

### Can't See Uploaded Files

Files are uploaded to:
- Datasets: `datasets/`
- Videos: `static/videos/`
- Results: `static/results/`
- Models: `models/`

## 🎓 Next Steps

1. **Test It Out**
   - Upload a small dataset
   - Train for a few epochs
   - Test inference on a short video

2. **Read the Docs**
   - Check README.md for detailed usage
   - Read ARCHITECTURE.md to understand the design

3. **Customize**
   - Modify hyperparameters
   - Adjust confidence thresholds
   - Try different model variants

4. **Extend**
   - Add new features (image inference?)
   - Integrate with other tools
   - Deploy to production

## 💡 Pro Tips

### Training
- Start with small epochs (10-20) to test
- Monitor GPU memory usage
- Use patience parameter for early stopping

### Inference
- Test with short videos first
- Adjust confidence threshold based on results
- Check GPU memory for long videos

### Development
- Keep the console open to see logs
- Use browser dev tools (F12) for debugging
- Check the logs/ directory for detailed info

## 🤝 Getting Help

1. Check error messages in:
   - Browser console (F12)
   - Terminal running the app
   - Training logs in models/ folder

2. Review documentation:
   - README.md for usage
   - ARCHITECTURE.md for understanding

3. Common patterns:
   - Dataset format issues → Check YOLO structure
   - Training errors → Verify dataset and hyperparameters
   - Inference errors → Check model path and video format

## 🎉 You're Ready!

Your refactored YOLOv9 platform is ready to use. The new modular structure makes it easy to:
- Add new features
- Fix bugs
- Scale up
- Maintain long-term

Happy training and inference! 🚀
