// Image Test tab — single image and batch uploads (POST /api/test-image, /api/test-images-batch)

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text == null ? "" : String(text);
  return div.innerHTML;
}

function initImageTestModeToggle() {
  document
    .querySelectorAll('input[name="imageTestMode"]')
    .forEach((input) => input.addEventListener("change", syncImageTestModePanes));
  syncImageTestModePanes();
}

function syncImageTestModePanes() {
  const single = document.querySelector(".mode-pane-single");
  const batch = document.querySelector(".mode-pane-batch");
  const isSingle = document.getElementById("modeSingle")?.checked;
  if (!single || !batch) return;
  if (isSingle) {
    single.removeAttribute("hidden");
    batch.setAttribute("hidden", "");
  } else {
    single.setAttribute("hidden", "");
    batch.removeAttribute("hidden");
  }
  updateImageTestButtonState();
}

function updateImageTestButtonState() {
  const btn = document.getElementById("runImageTestBtn");
  if (!btn) return;
  const modelPath = document.getElementById("testModelPath")?.value?.trim();
  const mode =
    document.querySelector('input[name="imageTestMode"]:checked')?.value ||
    "single";
  let hasFiles = false;
  if (mode === "single") {
    hasFiles = !!document.getElementById("imageFile")?.files?.[0];
  } else {
    hasFiles =
      (document.getElementById("imageBatchFiles")?.files?.length || 0) > 0;
  }
  btn.disabled = !modelPath || !hasFiles;
}

function handleImageSelect() {
  const input = document.getElementById("imageFile");
  const wrap = document.getElementById("imagePreviewWrap");
  const img = document.getElementById("imagePreview");
  const meta = document.getElementById("imagePreviewMeta");
  const f = input?.files?.[0];
  if (!f || !wrap || !img) {
    if (wrap) wrap.style.display = "none";
    updateImageTestButtonState();
    return;
  }
  wrap.style.display = "block";
  img.src = URL.createObjectURL(f);
  if (meta) {
    meta.textContent = `${f.name} (${(f.size / 1024).toFixed(1)} KB)`;
  }
  updateImageTestButtonState();
}

function handleBatchSelect() {
  const input = document.getElementById("imageBatchFiles");
  const wrap = document.getElementById("batchPreviewWrap");
  const grid = document.getElementById("batchPreviewGrid");
  const countEl = document.getElementById("batchCount");
  if (!wrap || !grid || !countEl) return;

  wrap.style.display = "none";
  grid.innerHTML = "";
  const files = input?.files ? Array.from(input.files) : [];
  if (files.length === 0) {
    updateImageTestButtonState();
    return;
  }

  wrap.style.display = "block";
  countEl.textContent = `${files.length} image${files.length === 1 ? "" : "s"}`;

  const maxThumbs = 24;
  files.slice(0, maxThumbs).forEach((f) => {
    const div = document.createElement("div");
    div.className = "batch-thumb";
    const im = document.createElement("img");
    im.src = URL.createObjectURL(f);
    im.alt = f.name;
    div.appendChild(im);
    const lab = document.createElement("span");
    lab.className = "batch-thumb-label";
    lab.textContent = f.name.length > 22 ? `${f.name.slice(0, 19)}…` : f.name;
    div.appendChild(lab);
    grid.appendChild(div);
  });

  if (files.length > maxThumbs) {
    const extra = document.createElement("div");
    extra.className = "batch-thumb batch-thumb-extra";
    extra.textContent = `+${files.length - maxThumbs}`;
    grid.appendChild(extra);
  }

  updateImageTestButtonState();
}

function renderSingleImageResults(stats, imageBase64) {
  const counts = stats.class_counts || {};
  const classLines = Object.entries(counts)
    .sort((a, b) => Number(a[0]) - Number(b[0]))
    .map(([c, n]) => `${c}:${n}`)
    .join(" · ");

  const empty = document.getElementById("imageTestEmpty");
  if (empty) empty.style.display = "none";

  const n = stats.total_detections ?? 0;
  const summaryText = `${n} detection${n === 1 ? "" : "s"}`;
  const insideDetails = classLines
    ? `<p class="imagetest-classes-lines">${escapeHtml(classLines)}</p>`
    : "<p>No per-class breakdown.</p>";

  return `
    <div class="detection-results detection-results--imagetest">
      <img class="image-result image-result--hero"
        src="data:image/jpeg;base64,${imageBase64}"
        alt="Annotated detection result" />
      <details class="imagetest-meta">
        <summary>${escapeHtml(summaryText)} · class breakdown (optional)</summary>
        ${insideDetails}
      </details>
    </div>`;
}

function renderBatchResults(results) {
  const tiles = results
    .map((r) => {
      if (!r.success) {
        return `<div class="batch-result-tile"><div class="batch-result-meta"><div class="batch-result-filename">${escapeHtml(r.filename)}</div><div class="batch-result-stats">${escapeHtml(r.error || "Detection failed")}</div></div></div>`;
      }
      const tc = r.stats?.total_detections ?? 0;
      return `<article class="batch-result-tile">
        <div class="batch-result-imgwrap"><img src="data:image/jpeg;base64,${r.image_base64}" alt=""/></div>
        <div class="batch-result-meta">
          <div class="batch-result-filename">${escapeHtml(r.filename)}</div>
          <div class="batch-result-stats"><strong>${tc}</strong> detection${tc === 1 ? "" : "s"}</div>
        </div>
      </article>`;
    })
    .join("");

  return `<div class="batch-results"><h3 class="sub-section-title" style="margin-bottom:12px;">Batch summary</h3><div class="batch-results-grid">${tiles}</div></div>`;
}

async function runImageTest() {
  const mode =
    document.querySelector('input[name="imageTestMode"]:checked')?.value ||
    "single";
  const modelPath = document.getElementById("testModelPath")?.value?.trim();
  const conf = parseFloat(
    document.getElementById("imageTestConfThres")?.value || "0.25",
  );
  const resultsEl = document.getElementById("imageTestResults");
  const progressEl = document.getElementById("imageTestProgress");
  const statusEl = document.getElementById("imageTestStatus");
  const btn = document.getElementById("runImageTestBtn");
  const empty = document.getElementById("imageTestEmpty");

  if (!modelPath) {
    alert("Please select a trained model");
    return;
  }

  async function finalizeOk() {
    if (progressEl) progressEl.style.display = "none";
    if (btn) btn.disabled = false;
    updateImageTestButtonState();
  }

  if (mode === "single") {
    const file = document.getElementById("imageFile")?.files?.[0];
    if (!file) {
      alert("Please select an image");
      return;
    }
    const formData = new FormData();
    formData.append("image", file);
    formData.append("model_path", modelPath);
    formData.append("conf_threshold", String(conf));

    if (progressEl) progressEl.style.display = "block";
    if (empty) empty.style.display = "none";
    if (btn) btn.disabled = true;
    if (statusEl) statusEl.textContent = "Running detection…";

    try {
      const res = await fetch("/api/test-image", { method: "POST", body: formData });
      const data = await res.json();
      if (data.success && data.image_base64) {
        if (statusEl) statusEl.textContent = "Done";
        resultsEl.innerHTML = renderSingleImageResults(
          data.stats || {},
          data.image_base64,
        );
      } else {
        if (statusEl) statusEl.textContent = "Failed";
        alert(data.error || "Detection failed");
        if (empty) empty.style.display = "block";
      }
    } catch (e) {
      if (statusEl) statusEl.textContent = "Failed";
      alert(e.message);
      if (empty) empty.style.display = "block";
    } finally {
      await finalizeOk();
    }
    return;
  }

  const inputFiles = document.getElementById("imageBatchFiles")?.files;
  if (!inputFiles?.length) {
    alert("Please select one or more images");
    return;
  }
  const formData = new FormData();
  for (let i = 0; i < inputFiles.length; i++) {
    formData.append("images", inputFiles[i]);
  }
  formData.append("model_path", modelPath);
  formData.append("conf_threshold", String(conf));

  if (progressEl) progressEl.style.display = "block";
  if (empty) empty.style.display = "none";
  if (btn) btn.disabled = true;
  if (statusEl)
    statusEl.textContent = `Processing ${inputFiles.length} image(s)…`;

  try {
    const res = await fetch("/api/test-images-batch", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (data.success && Array.isArray(data.results)) {
      if (statusEl) statusEl.textContent = "Done";
      if (empty) empty.style.display = "none";
      resultsEl.innerHTML = renderBatchResults(data.results);
    } else {
      if (statusEl) statusEl.textContent = "Failed";
      alert(data.error || "Batch detection failed");
      if (empty) empty.style.display = "block";
    }
  } catch (e) {
    if (statusEl) statusEl.textContent = "Failed";
    alert(e.message);
    if (empty) empty.style.display = "block";
  } finally {
    await finalizeOk();
  }
}

function initImageTestPage() {
  initImageTestModeToggle();
  updateImageTestButtonState();
  const testSel = document.getElementById("testModelPath");
  testSel?.addEventListener("change", updateImageTestButtonState);
}

initImageTestPage();
