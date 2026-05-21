from flask import Blueprint, jsonify, request

from app.services.tiling_service import preview_tiling
from tiling import TilingConfig

bp = Blueprint('tiling', __name__, url_prefix='/api/tiling')


@bp.route('/preview', methods=['POST'])
def tiling_preview():
    """Validate tiling on one training image (grid overlay + sample tiles)."""
    data = request.json or {}
    dataset_path = data.get('dataset_path')
    if not dataset_path:
        return jsonify({'success': False, 'error': 'dataset_path is required'}), 400

    config = TilingConfig.from_dict(data.get('tiling') or {
        'tile_size': data.get('tile_size', 2000),
        'grid_count': data.get('grid_count', 3),
        'overlap_ratio': data.get('overlap_ratio', 0.25),
        'min_box_visibility': data.get('min_box_visibility', 0.3),
        'neg_to_pos_ratio': data.get('neg_to_pos_ratio', 3),
        'roi_mask': data.get('roi_mask', True),
        'roi_min_overlap': data.get('roi_min_overlap', 0.05),
    })

    ok, payload = preview_tiling(
        dataset_path,
        image_stem=data.get('image_stem'),
        config=config,
    )
    if ok:
        return jsonify({'success': True, **payload})
    return jsonify({'success': False, **payload}), 400
