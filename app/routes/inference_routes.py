from flask import Blueprint, request, jsonify, current_app, send_file
from pathlib import Path
from werkzeug.utils import secure_filename
from app.services import inference_service
from app.utils.helpers import get_video_info

bp = Blueprint('inference', __name__, url_prefix='/api')

ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}
ALLOWED_IMAGE_EXTENSIONS = {'jpg', 'jpeg', 'png', 'bmp', 'webp'}


def allowed_video(filename):
    """Check if file extension is allowed for video upload"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS


def allowed_image(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS

@bp.route('/upload-video', methods=['POST'])
def upload_video():
    """Handle video upload for inference"""
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    video_file = request.files['video']
    
    if video_file.filename == '':
        return jsonify({'error': 'No video selected'}), 400
    
    if not allowed_video(video_file.filename):
        return jsonify({'error': f'Invalid file format. Allowed: {", ".join(ALLOWED_VIDEO_EXTENSIONS)}'}), 400
    
    # Save video
    filename = secure_filename(video_file.filename)
    video_path = Path(current_app.config['VIDEOS_FOLDER']) / filename
    video_file.save(video_path)
    
    # Get video info
    video_info = get_video_info(video_path)
    
    if video_info is None:
        return jsonify({'error': 'Could not read video file'}), 400
    
    return jsonify({
        'success': True,
        'filename': filename,
        'video_path': str(video_path),
        'info': video_info
    })

@bp.route('/run-inference', methods=['POST'])
def run_inference():
    """
    Run inference on uploaded video.
    
    Inference means using a trained model to detect objects in the video.
    The model will process each frame and draw bounding boxes around detected objects.
    """
    data = request.json
    video_filename = data.get('video_filename')
    model_path = data.get('model_path','models/best.pt' )
    conf_threshold = data.get('conf_threshold', 0.25)
    
    if not video_filename or not model_path:
        return jsonify({'error': 'Video filename and model path are required'}), 400
    
    video_path = Path(current_app.config['VIDEOS_FOLDER']) / video_filename
    
    if not video_path.exists():
        return jsonify({'error': 'Video file not found'}), 404
    
    if not Path(model_path).exists():
        return jsonify({'error': 'Model file not found'}), 404
    
    # Run inference
    success, result = inference_service.run_inference(
        video_path=video_path,
        model_path=model_path,
        conf_threshold=conf_threshold,
        videos_folder=current_app.config['VIDEOS_FOLDER'],
        results_folder=current_app.config['RESULTS_FOLDER'],
        yolov9_folder=current_app.config['YOLOV9_FOLDER']
    )
    
    if success:
        return jsonify(result)
    else:
        return jsonify(result), 500

@bp.route('/download-result/<path:filename>')
def download_result(filename):
    """Download inference result video"""
    file_path = Path(current_app.config['RESULTS_FOLDER']) / filename
    
    if file_path.exists():
        return send_file(file_path, as_attachment=True)
    
    return jsonify({'error': 'Result file not found'}), 404

@bp.route('/list-results')
def list_results():
    """List all inference results"""
    results_path = Path(current_app.config['RESULTS_FOLDER'])
    results = []
    
    if results_path.exists():
        for video_file in results_path.glob('*.mp4'):
            json_file = video_file.with_suffix('.json')
            stats = None
            
            if json_file.exists():
                import json
                with open(json_file, 'r') as f:
                    stats = json.load(f)
            
            results.append({
                'filename': video_file.name,
                'path': f'static/results/{video_file.name}',
                'size': video_file.stat().st_size,
                'stats': stats
            })
    
    # Sort by modification time (newest first)
    results.sort(key=lambda x: Path(current_app.config['RESULTS_FOLDER'], x['filename']).stat().st_mtime, reverse=True)
    
    return jsonify(results)


@bp.route('/test-image', methods=['POST'])
def test_image():
    """Run inference on a single uploaded image; returns base64-encoded JPEG."""
    if 'image' not in request.files:
        return jsonify({'success': False, 'error': 'No image file provided'}), 400

    image_file = request.files['image']
    if image_file.filename == '':
        return jsonify({'success': False, 'error': 'No image selected'}), 400

    if not allowed_image(image_file.filename):
        return jsonify({
            'success': False,
            'error': f'Invalid image format. Allowed: {", ".join(sorted(ALLOWED_IMAGE_EXTENSIONS))}',
        }), 400

    model_path = request.form.get('model_path') or request.form.get('modelPath')
    conf_threshold = float(request.form.get('conf_threshold', 0.25))

    if not model_path:
        return jsonify({'success': False, 'error': 'model_path is required'}), 400

    if not Path(model_path).exists():
        return jsonify({'success': False, 'error': 'Model file not found'}), 404

    image_bytes = image_file.read()
    ok, payload = inference_service.run_inference_image(
        image_bytes,
        model_path,
        conf_threshold,
        current_app.config['YOLOV9_FOLDER'],
        from_bytes=True,
    )

    if ok:
        return jsonify(payload)
    return jsonify({'success': False, **payload}), 500


@bp.route('/test-images-batch', methods=['POST'])
def test_images_batch():
    """Run inference on multiple images in one request."""
    files = request.files.getlist('images')
    if not files or all(f.filename == '' for f in files):
        return jsonify({'success': False, 'error': 'No image files provided'}), 400

    model_path = request.form.get('model_path') or request.form.get('modelPath')
    conf_threshold = float(request.form.get('conf_threshold', 0.25))

    if not model_path:
        return jsonify({'success': False, 'error': 'model_path is required'}), 400

    if not Path(model_path).exists():
        return jsonify({'success': False, 'error': 'Model file not found'}), 404

    results_out = []
    for f in files:
        if f.filename == '':
            continue
        if not allowed_image(f.filename):
            results_out.append({
                'filename': f.filename,
                'success': False,
                'error': 'Unsupported image type',
            })
            continue
        raw = f.read()
        ok, payload = inference_service.run_inference_image(
            raw,
            model_path,
            conf_threshold,
            current_app.config['YOLOV9_FOLDER'],
            from_bytes=True,
        )
        if ok:
            results_out.append({
                'filename': secure_filename(f.filename),
                'success': True,
                'image_base64': payload['image_base64'],
                'stats': payload['stats'],
            })
        else:
            results_out.append({
                'filename': secure_filename(f.filename),
                'success': False,
                'error': payload.get('error', 'Inference failed'),
            })

    return jsonify({'success': True, 'results': results_out})


@bp.route('/inference-frame', methods=['POST'])
def inference_frame():
    """
    Single video frame from webcam/live capture (JPEG bytes).
    Same response shape as /test-image for client reuse.
    """
    if 'frame' not in request.files:
        return jsonify({'success': False, 'error': 'No frame provided'}), 400

    frame_file = request.files['frame']

    model_path = request.form.get('model_path') or request.form.get('modelPath')
    conf_threshold = float(request.form.get('conf_threshold', 0.25))

    if not model_path:
        return jsonify({'success': False, 'error': 'model_path is required'}), 400

    if not Path(model_path).exists():
        return jsonify({'success': False, 'error': 'Model file not found'}), 404

    frame_bytes = frame_file.read()
    if not frame_bytes:
        return jsonify({'success': False, 'error': 'Empty frame'}), 400

    ok, payload = inference_service.run_inference_image(
        frame_bytes,
        model_path,
        conf_threshold,
        current_app.config['YOLOV9_FOLDER'],
        from_bytes=True,
    )

    if ok:
        return jsonify(payload)
    return jsonify({'success': False, **payload}), 500


@bp.route('/list-videos')
def list_videos():
    """List all uploaded videos"""
    videos_path = Path(current_app.config['VIDEOS_FOLDER'])
    videos = []
    
    if videos_path.exists():
        for video_file in videos_path.glob('*'):
            if video_file.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv', '.webm']:
                video_info = get_video_info(video_file)
                videos.append({
                    'filename': video_file.name,
                    'size': video_file.stat().st_size,
                    'info': video_info
                })
    
    return jsonify(videos)