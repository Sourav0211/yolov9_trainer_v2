// Live webcam inference — JPEG frames POSTed to /api/inference-frame

let liveStreaming = false;
let liveCaptureInterval = null;
let liveStream = null;
let livePendingFrame = false;

function getLiveElements() {
  return {
    video: document.getElementById("liveVideo"),
    img: document.getElementById("liveAnnotatedPreview"),
    model: document.getElementById("liveInferenceModelPath"),
    conf: document.getElementById("liveInferenceConfThres"),
    startBtn: document.getElementById("liveStartBtn"),
    stopBtn: document.getElementById("liveStopBtn"),
    status: document.getElementById("liveInferenceStatus"),
    statsHint: document.getElementById("liveLastStats"),
  };
}

async function startLiveInference() {
  const { video, model, startBtn, stopBtn, status, statsHint } =
    getLiveElements();
  const modelPath = model?.value?.trim();
  if (!modelPath) {
    alert("Select a trained model first");
    return;
  }

  if (!video || !navigator.mediaDevices?.getUserMedia) {
    alert("Camera is not available in this browser");
    return;
  }

  liveStreaming = false;
  livePendingFrame = false;

  try {
    liveStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: "environment" },
        width: { ideal: 960 },
        height: { ideal: 540 },
      },
      audio: false,
    });
  } catch (e) {
    alert(`Camera error: ${e.message}`);
    return;
  }

  video.srcObject = liveStream;
  await video.play();
  liveStreaming = true;
  if (startBtn) startBtn.disabled = true;
  if (stopBtn) stopBtn.disabled = false;
  if (statsHint) statsHint.textContent = "";
  if (status)
    status.textContent =
      "Camera on — frames are analyzed on the server (about every 180 ms while not busy).";

  const intervalMs = 180;
  if (liveCaptureInterval) clearInterval(liveCaptureInterval);
  liveCaptureInterval = setInterval(() => captureAndSendLiveFrame(), intervalMs);
}

function stopLiveInference() {
  liveStreaming = false;
  livePendingFrame = false;
  if (liveCaptureInterval) {
    clearInterval(liveCaptureInterval);
    liveCaptureInterval = null;
  }

  const { video, img, startBtn, stopBtn, status } = getLiveElements();
  if (liveStream) {
    liveStream.getTracks().forEach((t) => t.stop());
    liveStream = null;
  }
  if (video) video.srcObject = null;
  if (img) {
    img.style.display = "none";
    img.removeAttribute("src");
  }
  const emptyAnnotated = document.getElementById("liveAnnotatedEmpty");
  if (emptyAnnotated) emptyAnnotated.style.display = "flex";
  if (startBtn) startBtn.disabled = false;
  if (stopBtn) stopBtn.disabled = true;
  if (status) status.textContent = "Camera stopped.";
}

function captureAndSendLiveFrame() {
  const { video, img, model, conf, statsHint } = getLiveElements();
  if (!liveStreaming || !video?.videoWidth || livePendingFrame) return;

  const w = video.videoWidth;
  const h = video.videoHeight;
  const maxSide = 640;
  let tw = w;
  let th = h;
  if (w > h && w > maxSide) {
    tw = maxSide;
    th = Math.round((h / w) * maxSide);
  } else if (h >= w && h > maxSide) {
    th = maxSide;
    tw = Math.round((w / h) * maxSide);
  }

  const canvas = document.createElement("canvas");
  canvas.width = tw;
  canvas.height = th;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.drawImage(video, 0, 0, tw, th);

  livePendingFrame = true;
  const modelPath = model?.value?.trim();
  const confVal = parseFloat(conf?.value) || 0.25;

  canvas.toBlob(
    async (blob) => {
      if (!blob || !liveStreaming) {
        livePendingFrame = false;
        return;
      }
      const formData = new FormData();
      formData.append("frame", blob, "frame.jpg");
      formData.append("model_path", modelPath || "");
      formData.append("conf_threshold", String(confVal));

      try {
        const res = await fetch("/api/inference-frame", {
          method: "POST",
          body: formData,
        });
        const data = await res.json();
        if (data.success && data.image_base64 && img && liveStreaming) {
          img.src = `data:image/jpeg;base64,${data.image_base64}`;
          img.style.display = "block";
          const emptyAnnotated = document.getElementById("liveAnnotatedEmpty");
          if (emptyAnnotated) emptyAnnotated.style.display = "none";
          if (statsHint) {
            const t = data.stats?.total_detections ?? 0;
            statsHint.textContent = `Last processed frame — ${t} detection${t === 1 ? "" : "s"}.`;
          }
        } else if (statsHint && liveStreaming && data.error) {
          statsHint.textContent = `${data.error}`;
        }
      } catch {
        //
      } finally {
        livePendingFrame = false;
      }
    },
    "image/jpeg",
    0.82,
  );
}

document.addEventListener("click", (e) => {
  const navBtn = e.target.closest(".tab-button[data-tab]");
  if (
    navBtn &&
    navBtn.dataset.tab !== "liveInferenceTab" &&
    liveStreaming &&
    typeof stopLiveInference === "function"
  ) {
    stopLiveInference();
  }
});

function initLiveInferencePage() {
  const { stopBtn } = getLiveElements();
  if (stopBtn) stopBtn.disabled = true;
}

initLiveInferencePage();
