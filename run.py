"""
YOLOv9 Training Platform - Entry Point

This is the main entry point for running the application.
Flask uses an "application factory" pattern where the app is created by a function.
"""

from app import create_app

if __name__ == '__main__':
    app = create_app()
    
    print("=" * 60)
    print("✅ YOLOv9 Training Platform Started!")
    print("=" * 60)
    print(f"📂 Base directory: {app.config['BASE_DIR']}")
    print(f"📁 Datasets folder: {app.config['UPLOAD_FOLDER']}")
    print(f"🤖 Models folder: {app.config['MODELS_FOLDER']}")
    print(f"📦 Exports folder: {app.config['EXPORTS_FOLDER']}")
    print(f"🎥 Videos folder: {app.config['VIDEOS_FOLDER']}")
    print(f"📊 Results folder: {app.config['RESULTS_FOLDER']}")
    print("=" * 60)
    print("🚀 Open your browser to: http://localhost:5001")
    print("=" * 60)
    print()
    
    app.run(debug=True, host='0.0.0.0', port=5001, threaded=True)
