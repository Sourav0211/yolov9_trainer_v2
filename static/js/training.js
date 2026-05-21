// Training tab functionality

let trainingInterval = null;
let trainBatchShown = false;

function syncAugmentationSection() {
    const tilingOn = document.getElementById('enableTiling')?.checked ?? false;
    const section = document.getElementById('augmentationSection');
    if (section) {
        section.style.display = tilingOn ? 'block' : 'none';
    }
}

function renderTrainBatchSamples(status) {
    const samples = status.train_batch_samples || [];
    if (!samples.length) return;

    const panel = document.getElementById('trainBatchCheck');
    const grid = document.getElementById('trainBatchGrid');
    const prompt = document.getElementById('trainBatchCheckPrompt');
    if (!panel || !grid) return;

    if (status.train_batch_check_prompt && prompt) {
        prompt.textContent = status.train_batch_check_prompt;
    }

    grid.innerHTML = samples.map((url) => `
        <figure class="batch-result-tile">
            <a class="batch-result-imgwrap" href="${url}" target="_blank" rel="noopener">
                <img src="${url}" alt="Augmented training batch sample" loading="lazy">
            </a>
            <figcaption class="batch-result-caption">${url.split('/').pop()}</figcaption>
        </figure>
    `).join('');
    panel.style.display = 'block';
    trainBatchShown = true;
}

async function startTraining() {
    const enableTiling = document.getElementById('enableTiling')?.checked ?? false;
    const imgSize = parseInt(document.getElementById('imgSize').value);
    const config = {
        dataset_path: (document.getElementById('datasetPath')
            || document.getElementById('datasetSelect')
            || document.querySelector('select[name="dataset_path"]'))?.value,
        model_name: document.getElementById('modelName').value,
        epochs: parseInt(document.getElementById('epochs').value),
        batch_size: parseInt(document.getElementById('batchSize').value),
        img_size: imgSize,
        tile_size: 2000,
        grid_count: 3,
        patience: parseInt(document.getElementById('patience').value),
        conf_thres: parseFloat(document.getElementById('confThres').value),
        iou_thres: parseFloat(document.getElementById('iouThres').value),
        tiling_enabled: enableTiling,
        part_rotationally_symmetric: document.getElementById('partRotationalSymmetry')?.checked ?? true,
        part_vertically_symmetric: document.getElementById('partVerticalSymmetry')?.checked ?? true,
    };
    
    if (!config.dataset_path) {
        alert('Please select a dataset');
        return;
    }
    
    try {
        const response = await fetch('/api/train', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(config)
        });
        
        const result = await response.json();
        
        if (result.success) {
            trainBatchShown = false;
            const batchPanel = document.getElementById('trainBatchCheck');
            const batchGrid = document.getElementById('trainBatchGrid');
            if (batchPanel) batchPanel.style.display = 'none';
            if (batchGrid) batchGrid.innerHTML = '';
            document.getElementById('progressContainer').style.display = 'block';
            document.getElementById('progressEmpty').style.display = 'none';
            document.getElementById('trainBtn').disabled = true;
            alert('🚀 Training started! Monitor progress below.');
            monitorTraining();
        } else {
            alert('❌ Error: ' + result.error);
        }
    } catch (error) {
        alert('❌ Training failed: ' + error.message);
    }
}

function monitorTraining() {
    if (trainingInterval) {
        clearInterval(trainingInterval);
    }
    
    trainingInterval = setInterval(async () => {
        try {
            const response = await fetch('/api/training-status');
            const status = await response.json();
            
            const progressFill = document.getElementById('progressFill');
            let progress = 0;
            let barLabel = '';

            if (status.status === 'preprocessing' && status.preprocessing_progress) {
                const pp = status.preprocessing_progress;
                progress = pp.percent ?? 0;
                const detail = pp.detail ? ` — ${pp.detail}` : '';
                barLabel = `Preprocessing: ${pp.current}/${pp.total} (${progress}%)${detail}`;
            } else {
                progress = status.total_epochs > 0
                    ? (status.current_epoch / status.total_epochs * 100)
                    : 0;
                barLabel = `Epoch ${status.current_epoch}/${status.total_epochs} (${progress.toFixed(1)}%)`;
            }

            progressFill.style.width = Math.max(progress, 2) + '%';
            progressFill.textContent = barLabel;
            
            // Update logs
            const logsContainer = document.getElementById('logsContainer');
            logsContainer.textContent = status.logs.join('\n');
            logsContainer.scrollTop = logsContainer.scrollHeight;

            if (!trainBatchShown && status.train_batch_samples?.length) {
                renderTrainBatchSamples(status);
            }
            
            const updated = status.updated_at
                ? `Last update: ${new Date(status.updated_at * 1000).toLocaleTimeString()}`
                : '';
            const staleHint = document.getElementById('trainingStaleHint');
            if (staleHint && status.status === 'preprocessing') {
                const ageSec = status.updated_at ? (Date.now() / 1000 - status.updated_at) : 999;
                staleHint.textContent = ageSec > 90
                    ? `${updated} — no update in ${Math.floor(ageSec)}s. One large image can take 5–15+ min (many tiles). Watch logs for "tile 50/800..." or check CPU/disk.`
                    : updated;
            }

            if (status.status === 'completed' || status.status === 'failed' || status.status === 'stopped') {
                clearInterval(trainingInterval);
                document.getElementById('trainBtn').disabled = false;
                document.getElementById('stopBtn').disabled = true;
                loadModels();
            }
        } catch (error) {
            console.error('Error monitoring training:', error);
        }
    }, 2000);
}

async function stopTraining() {
    if (!confirm('Are you sure you want to stop training?')) return;
    
    try {
        const response = await fetch('/api/stop-training', {
            method: 'POST'
        });
        
        const result = await response.json();
        if (result.success) {
            alert('⚠️ Training stopped');
            document.getElementById('stopBtn').disabled = true;
        }
    } catch (error) {
        alert('Error stopping training: ' + error.message);
    }
}

async function checkTrainingStatus() {
    try {
        const response = await fetch('/api/training-status');
        const status = await response.json();
        
        if (status.status === 'training' || status.status === 'preprocessing') {
            document.getElementById('progressContainer').style.display = 'block';
            document.getElementById('progressEmpty').style.display = 'none';
            document.getElementById('trainBtn').disabled = true;
            if (status.train_batch_samples?.length) {
                renderTrainBatchSamples(status);
            }
            monitorTraining();
        }
    } catch (error) {
        console.error('Error checking training status:', error);
    }
}

document.addEventListener('DOMContentLoaded', () => {
    const tilingCheckbox = document.getElementById('enableTiling');
    if (tilingCheckbox) {
        tilingCheckbox.addEventListener('change', syncAugmentationSection);
    }
    syncAugmentationSection();
});
