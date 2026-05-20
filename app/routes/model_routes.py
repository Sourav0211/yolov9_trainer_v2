from flask import Blueprint, request, jsonify, send_file, current_app
from pathlib import Path
from app.services import model_service
from app.services import metrics_service

bp = Blueprint('model', __name__, url_prefix='/api')

@bp.route('/export-model', methods=['POST'])
def export_model():
    """Export trained model to different formats"""
    data = request.json
    model_path = data.get('model_path')
    export_format = data.get('format', 'onnx')
    
    success, result = model_service.export_model(
        model_path=model_path,
        export_format=export_format,
        yolov9_folder=current_app.config['YOLOV9_FOLDER'],
        exports_folder=current_app.config['EXPORTS_FOLDER']
    )
    
    if success:
        return jsonify(result)
    else:
        return jsonify(result), 500

@bp.route('/list-models')
def list_models():
    """List all trained models"""
    models = model_service.list_models(current_app.config['MODELS_FOLDER'])
    return jsonify(models)


@bp.route('/model-metrics/<run_name>', methods=['GET'])
def model_metrics(run_name):
    """Training CSV summary + cached validation (P, R, mAP) for a run under models/."""
    models_folder = Path(current_app.config['MODELS_FOLDER'])
    run_dir = metrics_service.resolve_run_directory(models_folder, run_name)
    if not run_dir:
        return jsonify({'error': 'Unknown or invalid model run'}), 404
    payload = metrics_service.get_metrics_payload(
        run_dir=run_dir,
        models_folder=models_folder,
        yolov9_folder=Path(current_app.config['YOLOV9_FOLDER']),
    )
    return jsonify(payload)


@bp.route('/model-metrics/<run_name>/validate', methods=['POST'])
def model_metrics_validate(run_name):
    """
    Run YOLOv9 val on best.pt and the dataset from train_config.json; caches validation_metrics.json.
    Optional JSON body: device, batch_size, imgsz (defaults from training config).
    """
    models_folder = Path(current_app.config['MODELS_FOLDER'])
    run_dir = metrics_service.resolve_run_directory(models_folder, run_name)
    if not run_dir:
        return jsonify({'error': 'Unknown or invalid model run'}), 404

    base = metrics_service.get_metrics_payload(
        run_dir=run_dir,
        models_folder=models_folder,
        yolov9_folder=Path(current_app.config['YOLOV9_FOLDER']),
    )
    opts = base.get('validate_options') or {}
    body = request.get_json(silent=True) or {}

    device = str(body.get('device') or opts.get('device') or 'cpu')
    try:
        batch_size = int(body.get('batch_size') or opts.get('batch_size') or 16)
    except (TypeError, ValueError):
        batch_size = 16
    try:
        imgsz = int(body.get('imgsz') or opts.get('imgsz') or 640)
    except (TypeError, ValueError):
        imgsz = 640

    weights = Path(str(body.get('weights') or opts.get('weights') or ''))
    data_yaml = Path(str(body.get('data_yaml') or opts.get('data_yaml') or ''))

    if not weights.is_file():
        weights = run_dir / 'weights' / 'best.pt'
    if not data_yaml.is_file():
        cfg = metrics_service.get_run_config(run_dir)
        dp = cfg.get('dataset_path')
        if dp:
            data_yaml = Path(dp) / 'data.yaml'

    ok, result = metrics_service.run_validation(
        run_dir=run_dir,
        yolov9_folder=Path(current_app.config['YOLOV9_FOLDER']),
        weights=weights,
        data_yaml=data_yaml,
        device=device,
        batch_size=batch_size,
        imgsz=imgsz,
    )
    if not ok:
        return jsonify(result), 500
    return jsonify(result)

@bp.route('/download/<path:filename>')
def download_file(filename):
    """Download exported models or results"""
    file_path = Path(current_app.config['EXPORTS_FOLDER']) / filename
    if file_path.exists():
        return send_file(file_path, as_attachment=True)
    return jsonify({'error': 'File not found'}), 404
