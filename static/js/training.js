// Training tab functionality

let trainingInterval = null;

async function startTraining() {
    const config = {
        dataset_path: (document.getElementById('datasetPath')
            || document.getElementById('datasetSelect')
            || document.querySelector('select[name="dataset_path"]'))?.value,
        model_name: document.getElementById('modelName').value,
        epochs: parseInt(document.getElementById('epochs').value),
        batch_size: parseInt(document.getElementById('batchSize').value),
        img_size: parseInt(document.getElementById('imgSize').value),
        patience: parseInt(document.getElementById('patience').value),
        conf_thres: parseFloat(document.getElementById('confThres').value),
        iou_thres: parseFloat(document.getElementById('iouThres').value),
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
            document.getElementById('progressContainer').style.display = 'block';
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
            
            // Update progress bar
            const progress = status.total_epochs > 0 
                ? (status.current_epoch / status.total_epochs * 100)
                : 0;
            
            document.getElementById('progressFill').style.width = progress + '%';
            document.getElementById('progressFill').textContent = 
                `Epoch ${status.current_epoch}/${status.total_epochs} (${progress.toFixed(1)}%)`;
            
            // Update logs
            const logsContainer = document.getElementById('logsContainer');
            logsContainer.textContent = status.logs.join('\n');
            logsContainer.scrollTop = logsContainer.scrollHeight;
            
            // Stop polling when training is done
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
        
        if (status.status === 'training') {
            document.getElementById('progressContainer').style.display = 'block';
            document.getElementById('trainBtn').disabled = true;
            monitorTraining();
        }
    } catch (error) {
        console.error('Error checking training status:', error);
    }
}
