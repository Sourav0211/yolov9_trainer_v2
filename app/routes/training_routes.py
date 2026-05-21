from flask import Blueprint, request, jsonify, send_file, current_app
from pathlib import Path
import torch
from app.services import training_service
from app.services.metrics_service import _safe_resolve_under

bp = Blueprint('training', __name__, url_prefix='/api')

@bp.route('/train', methods=['POST'])
def train_model():
    """Start model training with specified hyperparameters"""
    data = request.json
    dataset_path = data.get('dataset_path')
    model_name = data.get('model_name', 'gelan-c')
    
    tiling_enabled = data.get('tiling_enabled', data.get('enable_tiling', False))
    img_size = data.get('img_size', 640)

    # Hyperparameters
    hyperparams = {
        'epochs': data.get('epochs', 100),
        'batch_size': data.get('batch_size', 8 if tiling_enabled else 16),
        'img_size': img_size,
        'patience': data.get('patience', 50),
        'weights': data.get('weights', 'gelan-c.pt'),
        'device': data.get('device', '0' if torch.cuda.is_available() else 'cpu'),
        'conf_thres': data.get('conf_thres', 0.001),
        'iou_thres': data.get('iou_thres', 0.7),
        'tiling_enabled': tiling_enabled,
        'tile_size': data.get('tile_size', 2000),
        'tiling': {
            'tile_size': data.get('tile_size', 2000),
            'grid_count': data.get('grid_count', 3),
            'overlap_ratio': data.get('overlap_ratio', 0.25),
            'min_box_visibility': data.get('min_box_visibility', 0.3),
            'neg_to_pos_ratio': data.get('neg_to_pos_ratio', 3),
            'roi_mask': data.get('roi_mask', True),
            'roi_min_overlap': data.get('roi_min_overlap', 0.05),
        },
        'augmentation': {
            'part_rotationally_symmetric': data.get(
                'part_rotationally_symmetric',
                data.get('aug_rotational_symmetry', True),
            ),
            'part_vertically_symmetric': data.get(
                'part_vertically_symmetric',
                data.get('aug_vertical_symmetry', True),
            ),
        },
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
    models_folder = state.get('models_folder')
    run_name = state.get('model_name')
    if models_folder and run_name:
        urls = training_service.get_train_batch_sample_urls(models_folder, run_name)
        if urls:
            state['train_batch_samples'] = urls
    return jsonify(state)


@bp.route('/training-batch-image/<run_name>/<filename>')
def training_batch_image(run_name, filename):
    """Serve YOLO train_batch*.jpg sanity-check images from a run directory."""
    if not run_name or '..' in run_name or '/' in run_name or '\\' in run_name:
        return jsonify({'error': 'Invalid run name'}), 400
    if not filename.startswith('train_batch') or not filename.endswith('.jpg'):
        return jsonify({'error': 'Invalid filename'}), 400

    models_folder = Path(current_app.config['MODELS_FOLDER'])
    run_dir = models_folder / run_name
    if _safe_resolve_under(models_folder, run_dir) is None:
        return jsonify({'error': 'Invalid path'}), 400

    image_path = run_dir / filename
    if _safe_resolve_under(run_dir, image_path) is None or not image_path.is_file():
        return jsonify({'error': 'File not found'}), 404

    return send_file(image_path, mimetype='image/jpeg')

@bp.route('/stop-training', methods=['POST'])
def stop_training():
    """Stop running training"""
    success, message = training_service.stop_training()
    
    if success:
        return jsonify({'success': True, 'message': message})
    else:
        return jsonify({'error': message}), 400
