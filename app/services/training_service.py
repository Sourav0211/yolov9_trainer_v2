import subprocess
import threading
import re
import json
from pathlib import Path
from app.services.dataset_service import prepare_data_yaml_for_training

# Training state management (global for all requests)
training_state = {
    'status': 'idle',
    'progress': 0,
    'current_epoch': 0,
    'total_epochs': 0,
    'logs': [],
    'process': None
}

def get_training_state():
    """Get current training state"""
    return training_state

def run_training_thread(train_cmd, yolov9_path):
    """
    Run training in a background thread and capture output.
    """
    global training_state
    
    try:
        training_state['logs'].append("Starting training process...")
        
        # Start the training process
        process = subprocess.Popen(
            train_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=str(yolov9_path)
        )
        
        training_state['process'] = process
        
        # Read output line by line
        for line in iter(process.stdout.readline, ''):
            if not line:
                break
            
            line = line.strip()
            if line:
                training_state['logs'].append(line)
                
                # Keep only last 100 lines to prevent memory issues
                if len(training_state['logs']) > 100:
                    training_state['logs'] = training_state['logs'][-100:]
                
                # Parse epoch information
                epoch_match = re.search(r'Epoch\s+(\d+)/(\d+)', line)
                if epoch_match:
                    training_state['current_epoch'] = int(epoch_match.group(1))
                    training_state['total_epochs'] = int(epoch_match.group(2))
                    training_state['progress'] = int((training_state['current_epoch'] / training_state['total_epochs']) * 100)
                
                # Also try format like "1/100"
                simple_epoch = re.search(r'^\s*(\d+)/(\d+)', line)
                if simple_epoch:
                    training_state['current_epoch'] = int(simple_epoch.group(1))
                    training_state['total_epochs'] = int(simple_epoch.group(2))
                    training_state['progress'] = int((training_state['current_epoch'] / training_state['total_epochs']) * 100)
        
        # Wait for process to complete
        process.wait()
        
        if process.returncode == 0:
            training_state['status'] = 'completed'
            training_state['logs'].append("✅ Training completed successfully!")
        else:
            training_state['status'] = 'failed'
            training_state['logs'].append(f"❌ Training failed with return code {process.returncode}")
    
    except Exception as e:
        training_state['status'] = 'failed'
        training_state['logs'].append(f"❌ Error during training: {str(e)}")
    finally:
        training_state['process'] = None

def start_training(dataset_path, model_name, hyperparams, yolov9_folder, models_folder):
    """
    Start model training with specified hyperparameters.
    
    Args:
        dataset_path: Path to the dataset
        model_name: Name for the training run
        hyperparams: Dictionary of training hyperparameters
        yolov9_folder: Path to YOLOv9 repository
        models_folder: Path to save models
        
    Returns:
        tuple: (success: bool, message: str, config: dict or None)
    """
    global training_state
    
    # Check if training is already running
    if training_state['status'] == 'training':
        return False, 'Training is already in progress', None
    
    # Validate dataset path
    if not Path(dataset_path).exists():
        return False, 'Dataset path does not exist', None
    
    # Validate data.yaml exists and fix path entries for YOLO (cwd=yolov9/)
    data_yaml_path = Path(dataset_path) / 'data.yaml'
    if not data_yaml_path.exists():
        return False, 'data.yaml not found in dataset', None

    ok, yaml_message = prepare_data_yaml_for_training(dataset_path)
    if not ok:
        return False, yaml_message, None

    # Clone YOLOv9 repository if not exists
    yolov9_path = Path(yolov9_folder)
    if not yolov9_path.exists():
        try:
            training_state['logs'] = ['Cloning YOLOv9 repository...']
            subprocess.run([
                'git', 'clone', 
                'https://github.com/WongKinYiu/yolov9.git',
                str(yolov9_path)
            ], check=True)
            training_state['logs'].append('✅ YOLOv9 cloned successfully')
        except subprocess.CalledProcessError as e:
            return False, f'Failed to clone YOLOv9: {str(e)}', None
    
    # Build training command
    train_cmd = [
        'python', 'train.py',
        '--cfg', str(yolov9_path / 'models' / 'detect' / 'gelan-c.yaml'),
        '--hyp', str(yolov9_path / 'data' / 'hyps' / 'hyp.scratch-high.yaml'),
        '--data', str(data_yaml_path),
        '--epochs', str(hyperparams['epochs']),
        '--batch-size', str(hyperparams['batch_size']),
        '--imgsz', str(hyperparams['img_size']),
        '--device', hyperparams['device'],
        '--patience', str(hyperparams['patience']),
        '--name', model_name,
        '--project', models_folder,
        '--exist-ok',
        '--cache'
    ]
    
    # Add pretrained weights if specified
    if hyperparams.get('weights') and hyperparams['weights'] != 'none':
        weights_path = yolov9_path / hyperparams['weights']
        if weights_path.exists():
            train_cmd.extend(['--weights', str(weights_path)])
    
    # Save training configuration
    config_path = Path(models_folder) / model_name / 'train_config.json'
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        json.dump({
            'dataset_path': dataset_path,
            'hyperparameters': hyperparams,
            'command': ' '.join(train_cmd)
        }, f, indent=2)
    
    # Reset training state
    training_state = {
        'status': 'training',
        'progress': 0,
        'current_epoch': 0,
        'total_epochs': hyperparams['epochs'],
        'logs': [f'Starting training: {model_name}'],
        'process': None
    }
    
    # Start training in background thread
    training_thread = threading.Thread(
        target=run_training_thread,
        args=(train_cmd, yolov9_path),
        daemon=True
    )
    training_thread.start()
    
    return True, 'Training started! Monitor progress below.', hyperparams

def stop_training():
    """Stop running training"""
    global training_state
    
    if training_state['process']:
        training_state['process'].terminate()
        training_state['status'] = 'stopped'
        training_state['logs'].append('⚠️ Training stopped by user')
        return True, 'Training stopped'
    
    return False, 'No training in progress'
