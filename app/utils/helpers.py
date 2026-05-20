from pathlib import Path
import shutil

def find_dataset_root(extracted_path):
    """
    Find the actual dataset root after extraction.
    Handles cases where zip contains a single root folder.
    
    Returns the path where train/val/test folders are located.
    """
    extracted_path = Path(extracted_path)
    
    # Check if train/val are directly in the extracted path
    if (extracted_path / 'train').exists() or (extracted_path / 'val').exists():
        return extracted_path
    
    # Check if there's a single subdirectory that contains train/val
    subdirs = [d for d in extracted_path.iterdir() if d.is_dir()]
    
    if len(subdirs) == 1:
        subdir = subdirs[0]
        if (subdir / 'train').exists() or (subdir / 'val').exists():
            # Found it! Move everything up one level
            temp_path = extracted_path.parent / f'{extracted_path.name}_temp'
            shutil.move(str(subdir), str(temp_path))
            shutil.rmtree(extracted_path)
            shutil.move(str(temp_path), str(extracted_path))
            return extracted_path
    
    # Check common folder names
    for possible_name in ['dataset', 'data', 'yolo']:
        possible_path = extracted_path / possible_name
        if possible_path.exists() and ((possible_path / 'train').exists() or (possible_path / 'val').exists()):
            # Move everything up
            temp_path = extracted_path.parent / f'{extracted_path.name}_temp'
            shutil.move(str(possible_path), str(temp_path))
            shutil.rmtree(extracted_path)
            shutil.move(str(temp_path), str(extracted_path))
            return extracted_path
    
    return extracted_path

def get_video_info(video_path):
    """
    Get basic video information (duration, fps, frame count, resolution)
    Uses OpenCV to extract video metadata
    """
    import cv2
    
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        return None
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0
    
    cap.release()
    
    return {
        'fps': fps,
        'frame_count': frame_count,
        'width': width,
        'height': height,
        'duration': duration
    }
