from flask import Blueprint, request, jsonify, current_app
import torch
from app.services import training_service

bp = Blueprint('training', __name__, url_prefix='/api')

@bp.route('/train', methods=['POST'])
def train_model():
    """Start model training with specified hyperparameters"""
    data = request.json
    dataset_path = data.get('dataset_path')
    model_name = data.get('model_name', 'gelan-c')
    
    # Hyperparameters
    hyperparams = {
        'epochs': data.get('epochs', 100),
        'batch_size': data.get('batch_size', 16),
        'img_size': data.get('img_size', 640),
        'patience': data.get('patience', 50),
        'weights': data.get('weights', 'gelan-c.pt'),
        'device': data.get('device', '0' if torch.cuda.is_available() else 'cpu'),
        'conf_thres': data.get('conf_thres', 0.001),
        'iou_thres': data.get('iou_thres', 0.7),
    }
    
    success, message, config = training_service.start_training(
        dataset_path=dataset_path,
        model_name=model_name,
        hyperparams=hyperparams,
        yolov9_folder=current_app.config['YOLOV9_FOLDER'],
        models_folder=current_app.config['MODELS_FOLDER']
    )
    
    if success:
        return jsonify({
            'success': True,
            'message': message,
            'model_name': model_name,
            'config': config
        })
    else:
        return jsonify({'error': message}), 400

@bp.route('/training-status')
def training_status():
    """Get current training status"""
    state = training_service.get_training_state()
    return jsonify(state)

@bp.route('/stop-training', methods=['POST'])
def stop_training():
    """Stop running training"""
    success, message = training_service.stop_training()
    
    if success:
        return jsonify({'success': True, 'message': message})
    else:
        return jsonify({'error': message}), 400
