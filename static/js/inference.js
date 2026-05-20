// Inference tab functionality

let currentVideoFilename = null;

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text == null ? "" : String(text);
  return div.innerHTML;
}

function renderVideoDetectionResults(stats, outputVideoPath) {
  const videoSrc = outputVideoPath.startsWith("/")
    ? outputVideoPath
    : "/" + outputVideoPath;
  const classEntries = Object.entries(stats.class_counts || {}).sort(
    (a, b) => Number(a[0]) - Number(b[0]),
  );
  const classListHtml = classEntries
    .map(
      ([cls, count]) =>
        `<li><span class="class-name">Class ${escapeHtml(cls)}</span><span class="class-count">${count}</span></li>`,
    )
    .join("");

  return `
        <div class="detection-results">
            <h3>📊 Detection Results</h3>
            <div class="detection-results-body">
                <div class="detection-results-visual">
                    <video class="video-preview" controls>
                        <source src="${escapeHtml(videoSrc)}" type="video/mp4">
                        Your browser does not support the video tag.
                    </video>
                    <button class="btn btn-success detection-download-btn" type="button" onclick='downloadResult(${JSON.stringify(outputVideoPath)})'>
                        📥 Download Result Video
                    </button>
                </div>
                <aside class="detection-results-aside">
                    <div class="stats-strip" role="group" aria-label="Detection summary">
                        <div class="stat-chip">
                            <span class="stat-chip-value">${stats.total_detections ?? 0}</span>
                            <span class="stat-chip-label">Total detections</span>
                        </div>
                        <div class="stat-chip">
                            <span class="stat-chip-value">${stats.total_frames ?? 0}</span>
                            <span class="stat-chip-label">Frames</span>
                        </div>
                        <div class="stat-chip">
                            <span class="stat-chip-value">${stats.avg_detections_per_frame ?? 0}</span>
                            <span class="stat-chip-label">Avg / frame</span>
                        </div>
                        <div class="stat-chip">
                            <span class="stat-chip-value">${stats.fps ?? "—"}</span>
                            <span class="stat-chip-label">Video FPS</span>
                        </div>
                    </div>
                    <div class="class-distribution-panel">
                        <h4>Class distribution</h4>
                        <ul class="class-distribution-list">
                            ${classListHtml || '<li class="class-distribution-empty">No detections by class</li>'}
                        </ul>
                    </div>
                </aside>
            </div>
        </div>`;
}

async function handleVideoUpload() {
  const fileInput = document.getElementById("videoFile");

  if (!fileInput.files[0]) return;

  const formData = new FormData();
  formData.append("video", fileInput.files[0]);

  // Show uploading message
  document.getElementById("videoInfo").style.display = "block";
  document.getElementById("videoInfo").innerHTML =
    "<p>⏳ Uploading video...</p>";

  try {
    const response = await fetch("/api/upload-video", {
      method: "POST",
      body: formData,
    });

    const result = await response.json();

    if (result.success) {
      currentVideoFilename = result.filename;

      // Display video info
      const info = result.info;
      document.getElementById("videoInfo").innerHTML = `
                <h4>Video Information</h4>
                <p><strong>Filename:</strong> ${result.filename}</p>
                <p><strong>Resolution:</strong> ${info.width}x${info.height}</p>
                <p><strong>FPS:</strong> ${info.fps.toFixed(2)}</p>
                <p><strong>Duration:</strong> ${info.duration.toFixed(2)}s</p>
                <p><strong>Total Frames:</strong> ${info.frame_count}</p>
            `;

      // Enable inference button
      document.getElementById("runInferenceBtn").disabled = false;

      alert("✅ Video uploaded successfully!");
    } else {
      alert("❌ Error: " + result.error);
      document.getElementById("videoInfo").style.display = "none";
    }
  } catch (error) {
    alert("❌ Upload failed: " + error.message);
    document.getElementById("videoInfo").style.display = "none";
  }
}

async function runInference() {
  if (!currentVideoFilename) {
    alert("Please upload a video first");
    return;
  }

  const modelPath =
    typeof getSelectedModelPath === "function"
      ? getSelectedModelPath()
      : document.getElementById("inferenceModelPath")?.value;
  const confThreshold = parseFloat(
    document.getElementById("inferenceConfThres").value,
  );

  if (!modelPath) {
    alert("Please select a model");
    return;
  }

  // Show progress
  document.getElementById("inferenceProgress").style.display = "block";
  document.getElementById("runInferenceBtn").disabled = true;
  document.getElementById("inferenceStatus").textContent =
    "⏳ Running inference... This may take a while.";

  try {
    const response = await fetch("/api/run-inference", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_filename: currentVideoFilename,
        model_path: modelPath,
        conf_threshold: confThreshold,
      }),
    });

    const result = await response.json();

    if (result.success) {
      document.getElementById("inferenceStatus").textContent =
        "✅ Inference completed!";

      document.getElementById("inferenceResults").innerHTML =
        renderVideoDetectionResults(result.stats || {}, result.output_video);

      // Reload results list
      loadResults();
    } else {
      document.getElementById("inferenceStatus").textContent =
        "❌ Inference failed";
      alert("❌ Error: " + result.error);
    }
  } catch (error) {
    document.getElementById("inferenceStatus").textContent =
      "❌ Inference failed";
    alert("❌ Inference failed: " + error.message);
  } finally {
    document.getElementById("runInferenceBtn").disabled = false;
  }
}

async function loadResults() {
  try {
    const response = await fetch("/api/list-results");
    const results = await response.json();

    const resultsList = document.getElementById("resultsList");
    resultsList.innerHTML = "";

    if (results.length === 0) {
      resultsList.innerHTML =
        '<li class="result-item"><div>No inference results yet. Upload a video and run inference!</div></li>';
      return;
    }

    results.forEach((result) => {
      const li = document.createElement("li");
      li.className = "result-item";

      const sizeInMB = (result.size / (1024 * 1024)).toFixed(2);

      let statsHtml = "";
      if (result.stats) {
        statsHtml = `<small>
                    ${result.stats.total_frames} frames | 
                    ${result.stats.total_detections} detections | 
                    ${result.stats.fps} FPS
                </small>`;
      }

      li.innerHTML = `
                <div>
                    <h4>${result.filename}</h4>
                    <small>Size: ${sizeInMB} MB</small><br>
                    ${statsHtml}
                </div>
                <div class="result-actions">
                <button class="btn btn-primary" onclick="viewResult('${result.path}', ${JSON.stringify(result.stats).replace(/"/g, "&quot;")})">
            👁️ View
        </button>
                    <button class="btn btn-success" onclick="downloadResult('${result.path}')">
                        📥 Download
                    </button>
                </div>
            `;
      resultsList.appendChild(li);
    });
  } catch (error) {
    console.error("Error loading results:", error);
  }
}

function downloadResult(path) {
  // Extract just the filename from the path
  const filename = path.split("/").pop();
  window.location.href = `/api/download-result/${filename}`;
}

function viewResult(path, stats) {
  // Show the inference results section
  document.getElementById("inferenceProgress").style.display = "block";
  document.getElementById("inferenceStatus").textContent =
    "✅ Viewing previous result";

  document.getElementById("inferenceResults").innerHTML =
    renderVideoDetectionResults(stats || {}, path);
}

async function loadUploadedVideos() {
  try {
    const response = await fetch("/api/list-videos");
    const videos = await response.json();

    const select = document.getElementById("existingVideoSelect");
    select.innerHTML =
      '<option value="">-- Select from uploaded videos --</option>';

    videos.forEach((video) => {
      const option = document.createElement("option");
      option.value = video.filename;
      option.textContent = `${video.filename} (${(video.size / (1024 * 1024)).toFixed(2)} MB)`;
      select.appendChild(option);
    });
  } catch (error) {
    console.error("Error loading videos:", error);
  }
}

function selectExistingVideo() {
  const select = document.getElementById("existingVideoSelect");
  const filename = select.value;

  if (!filename) return;

  // Set as current video
  currentVideoFilename = filename;

  // Fetch video info
  fetch("/api/list-videos")
    .then((r) => r.json())
    .then((videos) => {
      const video = videos.find((v) => v.filename === filename);
      if (video && video.info) {
        document.getElementById("videoInfo").style.display = "block";
        document.getElementById("videoInfo").innerHTML = `
                    <h4>Video Information</h4>
                    <p><strong>Filename:</strong> ${video.filename}</p>
                    <p><strong>Resolution:</strong> ${video.info.width}x${video.info.height}</p>
                    <p><strong>FPS:</strong> ${video.info.fps.toFixed(2)}</p>
                    <p><strong>Duration:</strong> ${video.info.duration.toFixed(2)}s</p>
                    <p><strong>Total Frames:</strong> ${video.info.frame_count}</p>
                `;
        document.getElementById("runInferenceBtn").disabled = false;
      }
    });
}
