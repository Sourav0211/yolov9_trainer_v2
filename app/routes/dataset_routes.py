from flask import Blueprint, request, jsonify, current_app
from app.services import dataset_service

bp = Blueprint('dataset', __name__, url_prefix='/api')

@bp.route('/upload-dataset', methods=['POST'])
def upload_dataset():
    """Handle dataset upload in YOLO format"""
    if 'dataset' not in request.files:
        return jsonify({'error': 'No dataset file provided'}), 400
    
    dataset_file = request.files['dataset']
    dataset_name = request.form.get('dataset_name', 'dataset')
    
    success, result = dataset_service.upload_dataset(
        dataset_file, 
        dataset_name, 
        current_app.config['UPLOAD_FOLDER']
    )
    
    if success:
        return jsonify(result)
    else:
        return jsonify(result), 400

@bp.route('/list-datasets')
def list_datasets():
    """List all uploaded datasets"""
    datasets = dataset_service.list_datasets(current_app.config['UPLOAD_FOLDER'])
    return jsonify(datasets)
