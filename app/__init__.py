from flask import Flask
from pathlib import Path

def create_app():
    """
    Flask application factory pattern.
    This creates and configures the Flask app instance.
    """
    
    
    # Get base directory
    BASE_DIR = Path(__file__).parent.parent.resolve()
    app = Flask(__name__, 
            template_folder=str(BASE_DIR / 'templates'),
            static_folder=str(BASE_DIR / 'static'))
    
    # Configuration
    app.config['BASE_DIR'] = BASE_DIR
    app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024 * 1024  # 2GB max file size
    app.config['UPLOAD_FOLDER'] = str(BASE_DIR / 'datasets')
    app.config['MODELS_FOLDER'] = str(BASE_DIR / 'models')
    app.config['EXPORTS_FOLDER'] = str(BASE_DIR / 'exports')
    app.config['YOLOV9_FOLDER'] = str(BASE_DIR / 'yolov9')
    app.config['VIDEOS_FOLDER'] = str(BASE_DIR / 'static' / 'videos')
    app.config['RESULTS_FOLDER'] = str(BASE_DIR / 'static' / 'results')
    
    # Create necessary directories
    for folder_key in ['UPLOAD_FOLDER', 'MODELS_FOLDER', 'EXPORTS_FOLDER', 
                       'VIDEOS_FOLDER', 'RESULTS_FOLDER']:
        Path(app.config[folder_key]).mkdir(parents=True, exist_ok=True)
    
    # Register blueprints (routes)
    from app.routes import (
        dataset_routes,
        training_routes,
        model_routes,
        inference_routes,
        main_routes,
        tiling_routes,
    )
    
    app.register_blueprint(main_routes.bp)
    app.register_blueprint(dataset_routes.bp)
    app.register_blueprint(training_routes.bp)
    app.register_blueprint(model_routes.bp)
    app.register_blueprint(inference_routes.bp)
    app.register_blueprint(tiling_routes.bp)
    
    return app
