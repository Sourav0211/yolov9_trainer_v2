import subprocess
import shutil
import json
import torch
from pathlib import Path

def export_model(model_path, export_format, yolov9_folder, exports_folder):
    """
    Export trained model to different formats.
    
    Args:
        model_path: Path to the trained model file
        export_format: Format to export to (onnx, torchscript, etc.)
        yolov9_folder: Path to YOLOv9 repository
        exports_folder: Path to save exports
        
    Returns:
        tuple: (success: bool, result: dict)
    """
    if not Path(model_path).exists():
        return False, {'error': 'Model file does not exist'}
    
    yolov9_path = Path(yolov9_folder)
    
    if not yolov9_path.exists():
        return False, {'error': 'YOLOv9 repository not found. Please train a model first.'}
    
    export_cmd = [
        'python', str(yolov9_path / 'export.py'),
        '--weights', model_path,
        '--include', export_format,
        '--device', '0' if torch.cuda.is_available() else 'cpu',
        '--simplify',
        '--dynamic',
    ]
    
    if export_format == 'onnx':
        export_cmd.extend(['--opset', '12'])
    
    try:
        result = subprocess.run(
            export_cmd,
            capture_output=True,
            text=True,
            cwd=str(yolov9_path)
        )
        
        if result.returncode == 0:
            model_dir = Path(model_path).parent
            exported_files = list(model_dir.glob(f'*.{export_format}'))
            
            if exported_files:
                exported_path = exported_files[0]
                export_dest = Path(exports_folder) / exported_path.name
                export_dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(exported_path, export_dest)
                
                return True, {
                    'success': True,
                    'export_path': str(export_dest),
                    'format': export_format,
                    'file_size': exported_path.stat().st_size
                }
        
        return False, {
            'error': 'Export failed',
            'stdout': result.stdout,
            'stderr': result.stderr
        }
    
    except Exception as e:
        return False, {'error': f'Export error: {str(e)}'}

def list_models(models_folder):
    """
    List all trained models.
    
    Args:
        models_folder: Path to models folder
        
    Returns:
        list: List of model information dictionaries
    """
    models_path = Path(models_folder)
    models = []
    
    if models_path.exists():
        for model_dir in models_path.iterdir():
            if model_dir.is_dir():
                weights_dir = model_dir / 'weights'
                if weights_dir.exists():
                    best_weights = weights_dir / 'best.pt'
                    last_weights = weights_dir / 'last.pt'
                    
                    config_path = model_dir / 'train_config.json'
                    config = {}
                    if config_path.exists():
                        try:
                            with open(config_path, 'r') as f:
                                config = json.load(f)
                        except:
                            pass
                    
                    models.append({
                        'name': model_dir.name,
                        'path': str(model_dir),
                        'best_weights': str(best_weights) if best_weights.exists() else None,
                        'last_weights': str(last_weights) if last_weights.exists() else None,
                        'config': config
                    })
    
    return models
