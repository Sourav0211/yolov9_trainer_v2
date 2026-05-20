from flask import Blueprint, render_template, jsonify
import torch

bp = Blueprint('main', __name__)

@bp.route('/')
def index():
    """Main page with training and inference interface"""
    return render_template('index.html')

@bp.route('/api/check-gpu')
def check_gpu():
    """Check CUDA availability and GPU info"""
    import os
    
    gpu_available = torch.cuda.is_available()
    gpu_info = {
        'available': gpu_available,
        'device_name': torch.cuda.get_device_name(0) if gpu_available else 'CPU',
        'device_count': torch.cuda.device_count() if gpu_available else 0,
        'cuda_version': torch.version.cuda if gpu_available else None,
        'platform': 'M1 Mac' if not gpu_available and os.uname().machine == 'arm64' else ('Linux GPU' if gpu_available else 'CPU')
    }
    return jsonify(gpu_info)
