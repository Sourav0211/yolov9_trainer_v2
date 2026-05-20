import yaml
import zipfile
import shutil
from pathlib import Path
from app.utils.helpers import find_dataset_root

YOLO_REQUIRED_DIRS = ['train/images', 'train/labels', 'val/images', 'val/labels']


def _has_yolo_layout(dataset_dir):
    return all((dataset_dir / d).exists() for d in YOLO_REQUIRED_DIRS)


def _normalize_class_names(names):
    if names is None:
        return []
    if isinstance(names, dict):
        return [
            names[key]
            for key in sorted(names, key=lambda item: int(item) if str(item).isdigit() else str(item))
        ]
    if isinstance(names, list):
        return names
    return [str(names)]


def _count_images(images_dir):
    if not images_dir.exists():
        return 0
    return sum(1 for item in images_dir.iterdir() if item.is_file())


def resolve_dataset_root(dataset_dir):
    """Find the YOLO dataset root inside a datasets/ folder entry."""
    dataset_dir = Path(dataset_dir)
    if _has_yolo_layout(dataset_dir) or (dataset_dir / 'data.yaml').exists():
        return dataset_dir

    subdirs = [
        item for item in dataset_dir.iterdir()
        if item.is_dir() and not item.name.startswith('.')
    ]
    for subdir in sorted(subdirs, key=lambda item: item.name.lower()):
        if _has_yolo_layout(subdir) or (subdir / 'data.yaml').exists():
            return subdir

    return None


def _create_data_yaml(dataset_path):
    label_files = list((dataset_path / 'train/labels').glob('*.txt'))
    max_class = 0
    for label_file in label_files[:100]:
        try:
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        max_class = max(max_class, int(parts[0]))
        except OSError:
            continue

    nc = max_class + 1
    names = [f'class_{i}' for i in range(nc)]
    data_config = {
        'path': str(dataset_path.absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'nc': nc,
        'names': names,
    }
    if (dataset_path / 'test/images').exists():
        data_config['test'] = 'test/images'

    data_yaml_path = dataset_path / 'data.yaml'
    with open(data_yaml_path, 'w') as f:
        yaml.dump(data_config, f, default_flow_style=False)
    return data_config


def prepare_data_yaml_for_training(dataset_path):
    """
    Rewrite data.yaml so YOLO resolves train/val paths correctly.

    Training runs with cwd=yolov9/. If path is missing or relative (e.g.
    datasets/BW_Test1.0), YOLO resolves val/images under yolov9/val/images.
    """
    dataset_path = Path(dataset_path).resolve()
    data_yaml_path = dataset_path / 'data.yaml'
    if not data_yaml_path.exists():
        return False, 'data.yaml not found in dataset'

    with open(data_yaml_path, 'r') as f:
        config = yaml.safe_load(f) or {}

    config['path'] = str(dataset_path)

    for key in ('train', 'val', 'test'):
        value = config.get(key)
        if not value or not isinstance(value, str):
            continue
        value_path = Path(value)
        if value_path.is_absolute():
            try:
                config[key] = str(value_path.resolve().relative_to(dataset_path))
            except ValueError:
                config[key] = value

    if not config.get('train') and (dataset_path / 'train/images').exists():
        config['train'] = 'train/images'
    if not config.get('val') and (dataset_path / 'val/images').exists():
        config['val'] = 'val/images'

    missing = []
    for key in ('train', 'val'):
        rel = config.get(key)
        if not rel:
            missing.append(f'{key} not set in data.yaml')
            continue
        resolved = (dataset_path / rel).resolve()
        if not resolved.exists():
            missing.append(str(resolved))

    if missing:
        return False, (
            'Dataset paths not found on disk. YOLO looked for: '
            + ', '.join(missing)
            + '. Ensure train/images, train/labels, val/images, val/labels exist.'
        )

    with open(data_yaml_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    return True, None


def _build_dataset_info(dataset_dir):
    root = resolve_dataset_root(dataset_dir)
    if root is None:
        return None

    data_yaml = root / 'data.yaml'
    if not data_yaml.exists() and _has_yolo_layout(root):
        config = _create_data_yaml(root)
    elif data_yaml.exists():
        with open(data_yaml, 'r') as f:
            config = yaml.safe_load(f) or {}
    else:
        return None

    class_names = _normalize_class_names(config.get('names', []))
    num_classes = config.get('nc', len(class_names))

    return {
        'name': dataset_dir.name,
        'path': str(root.resolve()),
        'num_classes': num_classes,
        'class_names': class_names,
        'train_images': _count_images(root / 'train/images'),
        'val_images': _count_images(root / 'val/images'),
        'test_images': _count_images(root / 'test/images'),
    }


def upload_dataset(dataset_file, dataset_name, upload_folder):
    """
    Handle dataset upload in YOLO format.
    
    Args:
        dataset_file: File object from request
        dataset_name: Name for the dataset
        upload_folder: Path to upload folder
        
    Returns:
        tuple: (success: bool, result: dict or error: str)
    """
    # Create dataset directory
    dataset_path = Path(upload_folder) / dataset_name
    dataset_path.mkdir(parents=True, exist_ok=True)
    
    # Save and extract zip
    zip_path = dataset_path / 'dataset.zip'
    dataset_file.save(zip_path)
    
    try:
        # Extract to temporary location first
        temp_extract = dataset_path / 'temp_extract'
        temp_extract.mkdir(exist_ok=True)
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(temp_extract)
        
        # Find the actual dataset root (handles nested folders)
        actual_root = find_dataset_root(temp_extract)
        
        # Move contents to dataset_path if different
        if actual_root != dataset_path:
            for item in actual_root.iterdir():
                dest = dataset_path / item.name
                if dest.exists():
                    if dest.is_dir():
                        shutil.rmtree(dest)
                    else:
                        dest.unlink()
                shutil.move(str(item), str(dest))
            
            # Clean up temp directory
            if temp_extract.exists():
                shutil.rmtree(temp_extract)
        
        # Verify YOLO format structure
        required_dirs = ['train/images', 'train/labels', 'val/images', 'val/labels']
        missing_dirs = [d for d in required_dirs if not (dataset_path / d).exists()]
        
        if missing_dirs:
            # Provide helpful error message
            found_structure = []
            for item in dataset_path.rglob('*'):
                if item.is_dir():
                    rel_path = item.relative_to(dataset_path)
                    found_structure.append(str(rel_path))
            
            return False, {
                'error': f'Invalid YOLO format. Missing: {missing_dirs}',
                'found_structure': found_structure[:20],
                'help': 'Expected: train/images, train/labels, val/images, val/labels'
            }
        
        # Check for data.yaml
        data_yaml_path = dataset_path / 'data.yaml'
        if not data_yaml_path.exists():
            data_config = _create_data_yaml(dataset_path)
        
        # Remove zip file
        zip_path.unlink()
        
        # Get dataset statistics
        with open(data_yaml_path, 'r') as f:
            data_config = yaml.safe_load(f)
        
        train_count = len(list((dataset_path / 'train/images').glob('*')))
        val_count = len(list((dataset_path / 'val/images').glob('*')))
        test_count = len(list((dataset_path / 'test/images').glob('*'))) if (dataset_path / 'test/images').exists() else 0
        
        return True, {
            'success': True,
            'dataset_path': str(dataset_path),
            'num_classes': data_config.get('nc', 0),
            'class_names': data_config.get('names', []),
            'train_images': train_count,
            'val_images': val_count,
            'test_images': test_count
        }
    
    except Exception as e:
        import traceback
        return False, {
            'error': f'Error processing dataset: {str(e)}',
            'traceback': traceback.format_exc()
        }

def list_datasets(upload_folder):
    """
    List all uploaded datasets.
    
    Args:
        upload_folder: Path to datasets folder
        
    Returns:
        list: List of dataset information dictionaries
    """
    datasets_path = Path(upload_folder)
    datasets = []
    
    if datasets_path.exists():
        for dataset_dir in sorted(datasets_path.iterdir(), key=lambda item: item.name.lower()):
            if not dataset_dir.is_dir() or dataset_dir.name.startswith('.'):
                continue
            try:
                info = _build_dataset_info(dataset_dir)
                if info:
                    datasets.append(info)
            except (OSError, yaml.YAMLError, TypeError, ValueError):
                continue
    
    return datasets
