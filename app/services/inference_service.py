"""
Inference Service for YOLOv9

This service handles video inference using trained YOLOv9 models.

Key concepts:
- Inference: Using a trained model to make predictions on new data
- FPS (Frames Per Second): Processing speed - important for real-time applications
- Confidence threshold: Minimum score (0-1) for accepting detections
- NMS (Non-Maximum Suppression): Removing duplicate/overlapping detections
- Bounding boxes: Rectangular boxes drawn around detected objects
"""

import base64
import cv2
import inspect
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
import json
import onnxruntime as ort

from app.services.tiling_service import load_train_img_size, load_train_tiling_config
from tiling import TilingConfig
from tiling.inference import tile_and_predict


def _torch_load_pt_checkpoint(fpath, *, map_location):
    """
    Load a saved YOLO .pt checkpoint.

    PyTorch 2.6+ defaults ``torch.load(..., weights_only=True)``. Full training
    checkpoints unpickle NumPy arrays and dict metadata, which that mode rejects
    unless you opt into the legacy behavior. Local ``best.pt`` files from your
    own runs are trusted here, so ``weights_only=False`` is appropriate.
    """
    kwargs = {"map_location": map_location}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    return torch.load(str(fpath), **kwargs)


def _flatten_class_names(names_obj):
    """Turn YOLO checkpoint ``names`` (dict or list) into a zero-indexed list of strings."""
    if names_obj is None:
        return None
    if isinstance(names_obj, dict):
        def _sort_key(k):
            try:
                return int(k)
            except (TypeError, ValueError):
                return str(k)

        items = sorted(names_obj.items(), key=lambda kv: _sort_key(kv[0]))
        return [str(v) for _, v in items]
    if isinstance(names_obj, (list, tuple)):
        return [str(x) for x in names_obj]
    return None


def _class_names_from_checkpoint(model_data):
    """Best-effort class names saved in WongKinYiu / Ultralytics-style .pt checkpoints."""
    if not isinstance(model_data, dict):
        return None

    candidates = []

    raw = model_data.get("names")
    if raw is not None:
        candidates.append(raw)

    yml = model_data.get("yaml")
    if isinstance(yml, dict) and yml.get("names") is not None:
        candidates.append(yml["names"])

    if isinstance(model_data.get("opt"), dict):
        raw = model_data["opt"].get("names")
        if raw is not None:
            candidates.append(raw)

    for c in candidates:
        flattened = _flatten_class_names(c)
        if flattened:
            return flattened

    model_obj = model_data.get("model") or model_data.get("ema")
    if model_obj is not None and hasattr(model_obj, "names"):
        flattened = _flatten_class_names(getattr(model_obj, "names"))
        if flattened:
            return flattened

    return None


def _load_yolov9_detector(model_path, yolov9_folder):
    """
    Initialize ONNX session or PyTorch model once.
    Returns: (device, session_or_None, pytorch_model_or_None, class_names_or_None)
    """
    import sys

    yolov9_path = Path(yolov9_folder)
    if str(yolov9_path) not in sys.path:
        sys.path.insert(0, str(yolov9_path))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mp = Path(model_path)

    if mp.suffix.lower() == ".onnx":
        session = ort.InferenceSession(
            str(mp),
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        return device, session, None, None

    model_data = _torch_load_pt_checkpoint(mp, map_location=device)
    ckpt_names = _class_names_from_checkpoint(model_data)
    if isinstance(model_data, dict):
        model_obj = model_data.get("model", model_data.get("ema", None))
    else:
        model_obj = model_data

    if model_obj is None:
        raise RuntimeError("Could not extract model from checkpoint")

    model_obj = model_obj.float().eval().to(device)
    if ckpt_names is None and hasattr(model_obj, "names"):
        ckpt_names = _flatten_class_names(getattr(model_obj, "names"))
    return device, None, model_obj, ckpt_names


def _letterbox_batch_tensor(frame_bgr, device, imgsz=640):
    """RGB letterbox to stride-friendly size, return (BCHW tensor, (H,W), (H,W) original)."""
    from utils.augmentations import letterbox

    im0_hw = frame_bgr.shape[:2]  # (H, W)
    im_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    im_lb, _, _ = letterbox(im_rgb, new_shape=(imgsz, imgsz), auto=True)
    h, w = im_lb.shape[:2]
    img_chw = np.ascontiguousarray(im_lb.transpose((2, 0, 1)))
    img_t = torch.from_numpy(img_chw).to(device).float() / 255.0
    if img_t.ndim == 3:
        img_t = img_t.unsqueeze(0)
    return img_t, (h, w), im0_hw


def _coerce_prediction_for_nms(raw):
    """
    YOLOv9 Detect returns tensor or (tensor, aux). Dual heads return a list of tensors
    for the first tuple element — concatenate along the anchor dimension before NMS.
    """
    if isinstance(raw, (list, tuple)):
        p = raw[0]
        if isinstance(p, (list, tuple)) and p and isinstance(p[0], torch.Tensor):
            try:
                return torch.cat(list(p), dim=2)
            except (RuntimeError, ValueError):
                return p[-1]
        return p
    return raw


def _forward_raw_predictions(session, model, img_t, device):
    if session is not None:
        input_name = session.get_inputs()[0].name
        arr = session.run(None, {input_name: img_t.cpu().numpy()})[0]
        pred = torch.from_numpy(np.asarray(arr)).to(device)
        return pred
    with torch.no_grad():
        raw_out = model(img_t)
    return _coerce_prediction_for_nms(raw_out)


def _raw_detections_from_tensor(
    pred_in,
    img1_hw,
    tile_hw,
    device,
    conf_threshold,
):
    """Run NMS and scale boxes to tile/native pixel coords. Returns list of detection dicts."""
    from utils.general import non_max_suppression, scale_boxes

    pred = non_max_suppression(pred_in, conf_threshold, 0.45, classes=None, agnostic=False, max_det=300)
    detections = []
    for det in pred:
        if len(det):
            det = det.clone()
            det[:, :4] = scale_boxes(img1_hw, det[:, :4], tile_hw).round()
            for *xyxy, conf, cls in det:
                x1, y1, x2, y2 = map(float, xyxy)
                detections.append({
                    "class_id": int(cls),
                    "confidence": float(conf),
                    "xyxy": [x1, y1, x2, y2],
                })
    return detections


def _predict_tiles_batch(tiles_bgr, device, session, model, conf_threshold, imgsz):
    """Batch forward on equal-sized tile images; returns per-tile detection lists."""
    from utils.augmentations import letterbox
    from utils.general import non_max_suppression, scale_boxes

    if not tiles_bgr:
        return []

    tensors = []
    meta = []
    for tile in tiles_bgr:
        im_rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
        im_lb, _, _ = letterbox(im_rgb, new_shape=(imgsz, imgsz), auto=True)
        h, w = im_lb.shape[:2]
        img_chw = np.ascontiguousarray(im_lb.transpose((2, 0, 1)))
        img_t = torch.from_numpy(img_chw).to(device).float() / 255.0
        tensors.append(img_t)
        meta.append(((h, w), tile.shape[:2]))

    batch = torch.stack(tensors, dim=0)
    pred_in = _forward_raw_predictions(session, model, batch, device)
    pred = non_max_suppression(pred_in, conf_threshold, 0.45, classes=None, agnostic=False, max_det=300)

    results = []
    for i, (img1_hw, tile_hw) in enumerate(meta):
        det = pred[i] if i < len(pred) else pred[0]
        tile_dets = []
        if len(det):
            det = det.clone()
            det[:, :4] = scale_boxes(img1_hw, det[:, :4], tile_hw).round()
            for *xyxy, conf, cls in det:
                x1, y1, x2, y2 = map(float, xyxy)
                tile_dets.append({
                    "class_id": int(cls),
                    "confidence": float(conf),
                    "xyxy": [x1, y1, x2, y2],
                })
        results.append(tile_dets)
    return results


def _draw_detections_on_frame(frame_draw, detections, class_names=None):
    total_detections = len(detections)
    class_counts = {}
    for det in detections:
        class_id = det["class_id"]
        class_counts[class_id] = class_counts.get(class_id, 0) + 1

    lw = max(round(sum(frame_draw.shape) / 2 * 0.003), 2)
    box_color = (0, 220, 255)
    txt_color = (255, 255, 255)
    font_scale = lw / 3
    tf = max(lw - 1, 1)

    for det in detections:
        x1, y1, x2, y2 = map(int, det["xyxy"])
        conf = det["confidence"]
        class_id = det["class_id"]
        p1, p2 = (x1, y1), (x2, y2)
        cv2.rectangle(frame_draw, p1, p2, box_color, thickness=lw, lineType=cv2.LINE_AA)
        if class_names is not None and 0 <= class_id < len(class_names):
            name = class_names[class_id]
        else:
            name = str(class_id)
        label = f"{name} {float(conf):.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, tf)
        outside = p1[1] - th >= 3
        label_p2 = (p1[0] + tw, p1[1] - th - 3 if outside else p1[1] + th + 3)
        cv2.rectangle(frame_draw, p1, label_p2, box_color, -1, cv2.LINE_AA)
        text_org = (p1[0], p1[1] - 2 if outside else p1[1] + th + 2)
        cv2.putText(
            frame_draw,
            label,
            text_org,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            txt_color,
            tf,
            cv2.LINE_AA,
        )

    return {
        "total_detections": total_detections,
        "class_counts": class_counts,
        "detections": detections,
    }


def _detect_on_bgr_frame(
    frame_bgr,
    device,
    session,
    model,
    conf_threshold,
    class_names=None,
    *,
    imgsz=640,
    tiling_config=None,
):
    """
    Run one detection pass on a BGR OpenCV frame. Mutates a copy for drawing.
    Uses YOLOv9 letterbox + utils.general.non_max_suppression + scale_boxes.
    When tiling_config is set, tiles the image and merges with class-aware NMS.
    Returns: (annotated_bgr_numpy, stats_dict)
    """
    frame_draw = frame_bgr.copy()
    config = tiling_config or TilingConfig()

    def predict_fn(tiles):
        return _predict_tiles_batch(tiles, device, session, model, conf_threshold, imgsz)

    if tiling_config is not None:
        merged, _windows = tile_and_predict(
            frame_bgr,
            predict_fn,
            config=config,
            conf_threshold=conf_threshold,
        )
        stats = _draw_detections_on_frame(frame_draw, merged, class_names=class_names)
        stats["tiling"] = {"enabled": True, "tile_count": len(_windows)}
        return frame_draw, stats

    img_t, img1_hw, im0_hw = _letterbox_batch_tensor(frame_bgr, device, imgsz=imgsz)
    pred_in = _forward_raw_predictions(session, model, img_t, device)
    detections = _raw_detections_from_tensor(
        pred_in, img1_hw, im0_hw, device, conf_threshold
    )
    stats = _draw_detections_on_frame(frame_draw, detections, class_names=class_names)
    return frame_draw, stats


def run_inference_image(
    image_bytes_or_path,
    model_path,
    conf_threshold,
    yolov9_folder,
    *,
    from_bytes=False,
):
    """
    Run detection on one image.

    Args:
        image_bytes_or_path: Raw image bytes or filesystem path string
        model_path: Path to .pt or .onnx weights
        conf_threshold: NMS confidence threshold
        yolov9_folder: YOLOv9 repo root
        from_bytes: If True, first arg is JPEG/PNG bytes; else filesystem path.

    Returns:
        (success, result_dict) where result_dict includes jpeg_base64 and stats on success.
    """
    try:
        if from_bytes:
            arr = np.frombuffer(image_bytes_or_path, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        else:
            frame = cv2.imread(str(image_bytes_or_path))

        if frame is None:
            return False, {"error": "Could not decode image"}

        device, session, pytorch_model, class_names = _load_yolov9_detector(
            model_path, yolov9_folder
        )
        tiling_config = load_train_tiling_config(model_path)
        imgsz = load_train_img_size(model_path)
        annotated, stats = _detect_on_bgr_frame(
            frame,
            device,
            session,
            pytorch_model,
            conf_threshold,
            class_names=class_names,
            imgsz=imgsz,
            tiling_config=tiling_config,
        )

        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            return False, {"error": "Could not encode result image"}

        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return True, {"success": True, "image_base64": b64, "stats": stats}
    except Exception as e:
        import traceback

        return False, {
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


def run_inference(video_path, model_path, conf_threshold, videos_folder, results_folder, yolov9_folder):
    """
    Run YOLOv9 inference on a video file.
    
    Args:
        video_path: Path to input video
        model_path: Path to trained model (.pt file)
        conf_threshold: Confidence threshold for detections (0-1)
        videos_folder: Folder with uploaded videos
        results_folder: Folder to save results
        yolov9_folder: Path to YOLOv9 repository
        
    Returns:
        tuple: (success: bool, result: dict)
    """
    try:
        device, session, model, class_names = _load_yolov9_detector(
            model_path, yolov9_folder
        )

        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return False, {'error': 'Could not open video file'}
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Create output video writer
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_filename = f'inference_{timestamp}.mp4'
        output_path = Path(results_folder) / output_filename
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        # Statistics tracking
        total_detections = 0
        class_counts = {}
        frame_count = 0
        tiling_config = load_train_tiling_config(model_path)
        imgsz = load_train_img_size(model_path)

        # Process each frame
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1

            annotated_frame, fstats = _detect_on_bgr_frame(
                frame,
                device,
                session,
                model,
                conf_threshold,
                class_names=class_names,
                imgsz=imgsz,
                tiling_config=tiling_config,
            )
            total_detections += fstats["total_detections"]
            for cid, cnt in (fstats.get("class_counts") or {}).items():
                class_counts[int(cid)] = class_counts.get(int(cid), 0) + cnt
            out.write(annotated_frame)

            # Progress feedback (could be used for status updates)
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"Processing: {progress:.1f}% ({frame_count}/{total_frames} frames)")
        
        # Cleanup
        cap.release()
        out.release()

        # Convert to browser-compatible format
        import subprocess
        web_compatible_path = output_path.with_name(f'web_{output_path.name}')

        print(f"Converting video to browser format: {output_path}")
        ffmpeg_result = subprocess.run([
            'ffmpeg', '-y', '-i', str(output_path),
            '-c:v', 'libx264', '-preset', 'ultrafast',
            '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart',
            '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',  # Ensure even dimensions
            str(web_compatible_path)
        ], capture_output=True, text=True)

        if ffmpeg_result.returncode == 0:
            print("✅ FFmpeg conversion successful")
            output_path.unlink()
            web_compatible_path.rename(output_path)
        else:
            print(f"❌ FFmpeg conversion failed: {ffmpeg_result.stderr}")
            # Keep original video even if conversion fails

        # Continue with statistics...
        
        # Calculate statistics
        avg_detections_per_frame = total_detections / frame_count if frame_count > 0 else 0
        
        result = {
            'success': True,
            'output_video': f'static/results/{output_filename}',
            'stats': {
                'total_frames': frame_count,
                'total_detections': total_detections,
                'avg_detections_per_frame': round(avg_detections_per_frame, 2),
                'class_counts': class_counts,
                'video_duration': frame_count / fps,
                'resolution': f'{width}x{height}',
                'fps': fps
            }
        }
        
        # Save stats to JSON
        stats_path = output_path.with_suffix('.json')
        with open(stats_path, 'w') as f:
            json.dump(result['stats'], f, indent=2)
        
        return True, result
        
    except Exception as e:
        import traceback
        return False, {
            'error': f'Inference failed: {str(e)}',
            'traceback': traceback.format_exc()
        }

