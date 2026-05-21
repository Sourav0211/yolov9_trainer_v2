import subprocess
import threading
import re
import json
import time
from pathlib import Path
from app.services.dataset_service import prepare_data_yaml_for_training
from app.services.tiling_service import build_tiled_cache
from app.services.augmentation_service import (
    CLOSE_MOSAIC_EPOCHS,
    find_train_batch_samples,
    prepare_run_hyp,
)
from tiling import TilingConfig

# Training state management (global for all requests)
training_state = {
    'status': 'idle',
    'progress': 0,
    'current_epoch': 0,
    'total_epochs': 0,
    'logs': [],
    'process': None,
    'preprocessing_progress': None,
    'updated_at': None,
    'model_name': None,
    'models_folder': None,
    'train_batch_samples': [],
    'train_batch_check_prompt': None,
}

_cancel_event = threading.Event()


def get_training_state():
    """Return JSON-safe training state (never expose subprocess.Popen)."""
    state = dict(training_state)
    proc = state.pop('process', None)
    state['training_process_running'] = (
        proc is not None and proc.poll() is None
    )
    return state


def _touch_state():
    training_state['updated_at'] = time.time()


def _append_log(msg: str):
    training_state['logs'].append(msg)
    if len(training_state['logs']) > 100:
        training_state['logs'] = training_state['logs'][-100:]
    _touch_state()


def _set_preprocess_progress(phase: str, current: int, total: int, detail: str = ''):
    training_state['preprocessing_progress'] = {
        'phase': phase,
        'current': current,
        'total': total,
        'percent': int(100 * current / total) if total else 0,
        'detail': detail,
    }
    _touch_state()


def run_training_thread(train_cmd, yolov9_path):
    """
    Run training in a background thread and capture output.
    """
    global training_state

    try:
        training_state['preprocessing_progress'] = None
        _append_log("Starting training process...")

        process = subprocess.Popen(
            train_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=str(yolov9_path),
        )

        training_state['process'] = process
        _touch_state()

        for line in iter(process.stdout.readline, ''):
            if _cancel_event.is_set():
                process.terminate()
                break
            if not line:
                break

            line = line.strip()
            if line:
                _append_log(line)

                epoch_match = re.search(r'Epoch\s+(\d+)/(\d+)', line)
                if epoch_match:
                    training_state['current_epoch'] = int(epoch_match.group(1))
                    training_state['total_epochs'] = int(epoch_match.group(2))
                    training_state['progress'] = int(
                        (training_state['current_epoch'] / training_state['total_epochs']) * 100
                    )

                simple_epoch = re.search(r'^\s*(\d+)/(\d+)', line)
                if simple_epoch:
                    training_state['current_epoch'] = int(simple_epoch.group(1))
                    training_state['total_epochs'] = int(simple_epoch.group(2))
                    training_state['progress'] = int(
                        (training_state['current_epoch'] / training_state['total_epochs']) * 100
                    )

        process.wait()

        if _cancel_event.is_set():
            training_state['status'] = 'stopped'
            _append_log('⚠️ Training stopped by user')
        elif process.returncode == 0:
            training_state['status'] = 'completed'
            _append_log('✅ Training completed successfully!')
        else:
            training_state['status'] = 'failed'
            _append_log(f'❌ Training failed with return code {process.returncode}')

    except Exception as e:
        training_state['status'] = 'failed'
        _append_log(f'❌ Error during training: {str(e)}')
    finally:
        training_state['process'] = None
        training_state['preprocessing_progress'] = None
        _touch_state()


def _resolve_hyp_file(
    yolov9_path: Path,
    hyperparams: dict,
    *,
    models_folder: Path,
    model_name: str,
) -> tuple[Path, bool]:
    if hyperparams.get('tiling_enabled'):
        run_hyp = prepare_run_hyp(
            models_folder,
            model_name,
            hyperparams.get('augmentation'),
        )
        if run_hyp is not None:
            return run_hyp, True
    return yolov9_path / 'data' / 'hyps' / 'hyp.scratch-high.yaml', False


def get_train_batch_sample_urls(models_folder: Path, model_name: str) -> list[str]:
    run_dir = Path(models_folder) / model_name
    return [
        f'/api/training-batch-image/{model_name}/{p.name}'
        for p in find_train_batch_samples(run_dir)
    ]


def _run_training_pipeline(
    dataset_path: Path,
    model_name: str,
    hyperparams: dict,
    yolov9_folder: str,
    models_folder: str,
):
    """Background: tiling (optional) → YOLO train.py."""
    global training_state

    tiling_enabled = bool(hyperparams.get('tiling_enabled'))
    tiling_config = TilingConfig.from_dict(hyperparams.get('tiling') or {})
    if tiling_enabled and hyperparams.get('tile_size'):
        tiling_config.tile_size = int(hyperparams['tile_size'])

    dataset_path_training = dataset_path
    tiling_manifest = None
    cache_root = None
    data_yaml_path = dataset_path / 'data.yaml'

    try:
        if tiling_enabled:
            training_state['status'] = 'preprocessing'
            _set_preprocess_progress('tiling', 0, 1, 'starting')
            _append_log(
                f'Preprocessing dataset with tiling (tile_size={tiling_config.tile_size})...'
            )

            def _progress(split, idx, total, name):
                _set_preprocess_progress('tiling', idx, total, f'{split}: {name}')

            force_rebuild = bool(hyperparams.get('force_rebuild_tiles', False))
            ok_tile, msg_tile, tiling_manifest = build_tiled_cache(
                dataset_path,
                config=tiling_config,
                log_fn=_append_log,
                force_rebuild=force_rebuild,
                progress_fn=_progress,
                cancel_check=_cancel_event.is_set,
            )
            if _cancel_event.is_set():
                training_state['status'] = 'stopped'
                _append_log('⚠️ Preprocessing stopped by user')
                return
            if not ok_tile:
                training_state['status'] = 'failed'
                _append_log(f'❌ Dataset tiling failed: {msg_tile}')
                return

            cache_root = Path(msg_tile)
            dataset_path_training = cache_root
            data_yaml_path = cache_root / 'data.yaml'
            ok, yaml_message = prepare_data_yaml_for_training(cache_root)
            if not ok:
                training_state['status'] = 'failed'
                _append_log(f'❌ {yaml_message}')
                return

        yolov9_path = Path(yolov9_folder)
        if not yolov9_path.exists():
            _append_log('Cloning YOLOv9 repository...')
            subprocess.run(
                ['git', 'clone', 'https://github.com/WongKinYiu/yolov9.git', str(yolov9_path)],
                check=True,
            )
            _append_log('✅ YOLOv9 cloned successfully')

        hyp_path, fine_defect_aug = _resolve_hyp_file(
            yolov9_path,
            hyperparams,
            models_folder=Path(models_folder),
            model_name=model_name,
        )

        train_cmd = [
            'python', 'train.py',
            '--cfg', str(yolov9_path / 'models' / 'detect' / 'gelan-c.yaml'),
            '--hyp', str(hyp_path),
            '--data', str(data_yaml_path),
            '--epochs', str(hyperparams['epochs']),
            '--batch-size', str(hyperparams['batch_size']),
            '--imgsz', str(hyperparams['img_size']),
            '--device', hyperparams['device'],
            '--patience', str(hyperparams['patience']),
            '--name', model_name,
            '--project', models_folder,
            '--exist-ok',
            '--cache',
        ]
        if fine_defect_aug:
            train_cmd.extend(['--close-mosaic', str(CLOSE_MOSAIC_EPOCHS)])
        if hyperparams.get('weights') and hyperparams['weights'] != 'none':
            weights_path = yolov9_path / hyperparams['weights']
            if weights_path.exists():
                train_cmd.extend(['--weights', str(weights_path)])

        train_config = {
            'dataset_path_original': str(dataset_path.resolve()),
            'dataset_path_training': str(dataset_path_training.resolve()),
            'hyperparameters': hyperparams,
            'hyp_file': str(hyp_path),
            'augmentation': hyperparams.get('augmentation'),
            'fine_defect_augmentation': fine_defect_aug,
            'command': ' '.join(train_cmd),
            'tiling': {
                'enabled': tiling_enabled,
                'cache_path': str(cache_root) if cache_root else None,
                **tiling_config.to_dict(),
            },
        }
        if tiling_manifest:
            train_config['tiling_manifest'] = tiling_manifest.get('summary', tiling_manifest)

        config_path = Path(models_folder) / model_name / 'train_config.json'
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, 'w') as f:
            json.dump(train_config, f, indent=2)

        training_state['status'] = 'training'
        training_state['progress'] = 0
        training_state['current_epoch'] = 0
        training_state['total_epochs'] = hyperparams['epochs']
        training_state['preprocessing_progress'] = None
        training_state['model_name'] = model_name
        training_state['models_folder'] = str(models_folder)
        training_state['train_batch_samples'] = []
        training_state['train_batch_check_prompt'] = (
            'Are the defects still clearly visible in the augmented samples? '
            'If not, reduce augmentation further.'
        )
        _append_log(f'Starting training: {model_name}')
        run_training_thread(train_cmd, yolov9_path)

    except subprocess.CalledProcessError as e:
        training_state['status'] = 'failed'
        _append_log(f'❌ Failed to clone YOLOv9: {str(e)}')
    except Exception as e:
        training_state['status'] = 'failed'
        _append_log(f'❌ Pipeline error: {str(e)}')
    finally:
        if training_state['status'] in ('preprocessing',):
            training_state['preprocessing_progress'] = None
        _touch_state()


def start_training(dataset_path, model_name, hyperparams, yolov9_folder, models_folder):
    """
    Validate inputs and start preprocessing + training in a background thread.
    """
    global training_state

    if training_state['status'] in ('training', 'preprocessing'):
        return False, 'Training is already in progress', None

    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        return False, 'Dataset path does not exist', None

    data_yaml_path = dataset_path / 'data.yaml'
    if not data_yaml_path.exists():
        return False, 'data.yaml not found in dataset', None

    ok, yaml_message = prepare_data_yaml_for_training(dataset_path)
    if not ok:
        return False, yaml_message, None

    _cancel_event.clear()

    tiling_on = bool(hyperparams.get('tiling_enabled'))
    training_state = {
        'status': 'preprocessing' if tiling_on else 'training',
        'progress': 0,
        'current_epoch': 0,
        'total_epochs': hyperparams['epochs'],
        'logs': [
            'Queued: preprocessing...' if tiling_on else f'Queued: starting training {model_name}...',
        ],
        'process': None,
        'preprocessing_progress': {'phase': 'queued', 'current': 0, 'total': 1, 'percent': 0, 'detail': ''},
        'updated_at': time.time(),
        'model_name': model_name,
        'models_folder': str(models_folder),
        'train_batch_samples': [],
        'train_batch_check_prompt': None,
    }

    thread = threading.Thread(
        target=_run_training_pipeline,
        args=(dataset_path, model_name, hyperparams, yolov9_folder, models_folder),
        daemon=True,
    )
    thread.start()

    return True, 'Training started! Monitor progress below.', hyperparams


def stop_training():
    """Stop preprocessing or running training."""
    global training_state

    if training_state['status'] not in ('training', 'preprocessing'):
        return False, 'No training in progress'

    _cancel_event.set()

    if training_state['process']:
        training_state['process'].terminate()

    training_state['status'] = 'stopped'
    _append_log('⚠️ Stop requested — halting after current step')
    return True, 'Stop requested'
