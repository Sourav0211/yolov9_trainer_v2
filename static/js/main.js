// Main JavaScript - Common utilities and initialization

// Initialize on page load
window.onload = function () {
  checkGPU();
  loadDatasets();
  loadModels();
  checkTrainingStatus();
  loadResults();
  loadUploadedVideos();

  // Setup tab switching
  setupTabs();
};

// Tab management
function setupTabs() {
  const tabButtons = document.querySelectorAll(".tab-button");
  const tabContents = document.querySelectorAll(".tab-content");

  tabButtons.forEach((button) => {
    button.addEventListener("click", () => {
      // Remove active class from all
      tabButtons.forEach((btn) => btn.classList.remove("active"));
      tabContents.forEach((content) => content.classList.remove("active"));

      // Add active class to clicked tab
      button.classList.add("active");
      const tabId = button.getAttribute("data-tab");
      document.getElementById(tabId).classList.add("active");
    });
  });
}

// Check GPU availability
async function checkGPU() {
  try {
    const response = await fetch("/api/check-gpu");
    const gpuInfo = await response.json();

    const statusDiv = document.getElementById("gpuStatus");
    if (gpuInfo.available) {
      statusDiv.innerHTML = `✅ GPU: ${gpuInfo.device_name} (CUDA ${gpuInfo.cuda_version})`;
      statusDiv.classList.add("active");
    } else {
      statusDiv.innerHTML = `⚠️ ${gpuInfo.platform} (No GPU detected)`;
    }
  } catch (error) {
    console.error("Error checking GPU:", error);
  }
}

// Dataset management
async function handleDatasetUpload() {
  const fileInput = document.getElementById("datasetFile");
  const datasetName = document.getElementById("datasetName").value;

  if (!fileInput.files[0]) return;

  const formData = new FormData();
  formData.append("dataset", fileInput.files[0]);
  formData.append("dataset_name", datasetName);

  try {
    const response = await fetch("/api/upload-dataset", {
      method: "POST",
      body: formData,
    });

    const result = await response.json();

    if (result.success) {
      document.getElementById("numClasses").textContent = result.num_classes;
      document.getElementById("trainImages").textContent = result.train_images;
      document.getElementById("valImages").textContent = result.val_images;
      document.getElementById("testImages").textContent =
        result.test_images || 0;
      document.getElementById("classNames").textContent =
        result.class_names.join(", ");
      document.getElementById("datasetInfo").style.display = "block";

      alert("✅ Dataset uploaded successfully!");
      loadDatasets();
    } else {
      alert("❌ Error: " + result.error);
    }
  } catch (error) {
    alert("❌ Upload failed: " + error.message);
  }
}

function formatClassNames(classNames) {
  if (Array.isArray(classNames)) {
    return classNames.join(", ");
  }
  if (classNames && typeof classNames === "object") {
    return Object.keys(classNames)
      .sort((a, b) => Number(a) - Number(b))
      .map((key) => classNames[key])
      .join(", ");
  }
  return classNames ? String(classNames) : "";
}

function findDatasetListElement() {
  const byId = document.getElementById("datasetsList");
  if (byId) return byId;

  const heading = Array.from(
    document.querySelectorAll("h2, h3, h4, h5, label, p, span, div"),
  ).find((el) => /available datasets/i.test(el.textContent || ""));
  if (!heading) return null;

  let sibling = heading.nextElementSibling;
  while (sibling) {
    if (sibling.tagName === "UL" || sibling.tagName === "OL") {
      sibling.id = sibling.id || "datasetsList";
      sibling.classList.add("models-list");
      return sibling;
    }
    sibling = sibling.nextElementSibling;
  }

  const list = document.createElement("ul");
  list.id = "datasetsList";
  list.className = "models-list";
  heading.insertAdjacentElement("afterend", list);
  return list;
}

function findDatasetSelectElement() {
  return (
    document.getElementById("datasetPath") ||
    document.getElementById("datasetSelect") ||
    document.querySelector('select[name="dataset_path"]') ||
    Array.from(document.querySelectorAll("label")).reduce((found, label) => {
      if (found) return found;
      if (!/^dataset:?$/i.test((label.textContent || "").trim())) return null;
      const controlId = label.getAttribute("for");
      if (controlId) {
        const control = document.getElementById(controlId);
        if (control && control.tagName === "SELECT") return control;
      }
      const select = label.parentElement?.querySelector("select");
      return select || null;
    }, null)
  );
}

function populateDatasetSelect(select, datasets, placeholder) {
  if (!select) return;
  select.innerHTML = `<option value="">${placeholder}</option>`;
  datasets.forEach((dataset) => {
    const option = document.createElement("option");
    option.value = dataset.path;
    option.textContent = dataset.name;
    select.appendChild(option);
  });
}

async function loadDatasets() {
  try {
    const response = await fetch("/api/list-datasets");
    if (!response.ok) {
      throw new Error(`list-datasets failed: ${response.status}`);
    }

    const datasets = await response.json();
    if (!Array.isArray(datasets)) {
      throw new Error("list-datasets did not return an array");
    }

    const datasetsList = findDatasetListElement();
    const datasetSelect = findDatasetSelectElement();
    const inferenceDatasetSelect = document.getElementById(
      "inferenceDatasetPath",
    );

    if (!datasetsList && !datasetSelect) {
      console.error(
        "loadDatasets: no target elements found. Add id='datasetsList' and id='datasetPath' to the page.",
      );
      return;
    }

    if (datasetsList) {
      datasetsList.innerHTML = "";
    }
    populateDatasetSelect(datasetSelect, datasets, "Select dataset");
    populateDatasetSelect(
      inferenceDatasetSelect,
      datasets,
      "Select dataset",
    );

    datasets.forEach((dataset) => {
      const classNames = formatClassNames(dataset.class_names);
      const trainImages = dataset.train_images ?? "-";
      const valImages = dataset.val_images ?? "-";

      if (datasetsList) {
        const li = document.createElement("li");
        li.className = "model-item";
        li.innerHTML = `
          <div>
            <h4>${dataset.name}</h4>
            <small>${dataset.num_classes ?? "?"} classes | Train: ${trainImages} | Val: ${valImages}</small><br>
            <small style="color: #666;">${classNames}</small>
          </div>
        `;
        datasetsList.appendChild(li);
      }
    });

    console.info(`loadDatasets: rendered ${datasets.length} dataset(s)`);
  } catch (error) {
    console.error("Error loading datasets:", error);
  }
}

function findModelsListElement() {
  const byId = document.getElementById("modelsList");
  if (byId) return byId;

  const heading = Array.from(document.querySelectorAll("h2, h3, h4")).find(
    (el) => /trained models/i.test(el.textContent || ""),
  );
  if (!heading) return null;

  let sibling = heading.nextElementSibling;
  while (sibling) {
    if (sibling.tagName === "UL" || sibling.tagName === "OL") {
      sibling.id = sibling.id || "modelsList";
      sibling.classList.add("models-list");
      return sibling;
    }
    sibling = sibling.nextElementSibling;
  }
  return null;
}

function findModelSelectElements() {
  const selects = new Set();
  [
    "inferenceModelPath",
    "modelPath",
    "testModelPath",
    "liveInferenceModelPath",
    "modelSelect",
  ].forEach(
    (id) => {
      const el = document.getElementById(id);
      if (el && el.tagName === "SELECT") selects.add(el);
    },
  );

  document
    .querySelectorAll('select[name="model_path"]')
    .forEach((el) => selects.add(el));

  Array.from(document.querySelectorAll("label")).forEach((label) => {
    const text = (label.textContent || "").trim();
    if (!/trained model|select model/i.test(text)) return;

    const controlId = label.getAttribute("for");
    if (controlId) {
      const control = document.getElementById(controlId);
      if (control && control.tagName === "SELECT") selects.add(control);
    }
    const select = label.parentElement?.querySelector("select");
    if (select) selects.add(select);
  });

  return Array.from(selects);
}

function populateModelSelects(selects, models) {
  selects.forEach((select) => {
    select.innerHTML = '<option value="">Select model</option>';
    models.forEach((model) => {
      if (!model.best_weights) return;
      const option = document.createElement("option");
      option.value = model.best_weights;
      option.textContent = `${model.name} (best)`;
      select.appendChild(option);
    });
  });
}

function getSelectedModelPath() {
  const selects = findModelSelectElements();
  const selected = selects.find((select) => select.value);
  if (selected) return selected.value;
  return document.getElementById("inferenceModelPath")?.value || "";
}

async function loadModels() {
  try {
    const response = await fetch("/api/list-models");
    const models = await response.json();

    const modelsList = findModelsListElement();
    const modelSelects = findModelSelectElements();

    if (modelsList) {
      modelsList.innerHTML = "";
    }
    populateModelSelects(modelSelects, models);

    if (!modelsList && modelSelects.length === 0) {
      console.error(
        "loadModels: no target elements found. Add id='modelsList' and id='inferenceModelPath'.",
      );
      return;
    }

    if (models.length === 0) {
      if (modelsList) {
        modelsList.innerHTML =
          '<li class="model-item"><div>No trained models yet. Upload a dataset and start training!</div></li>';
      }
      return;
    }

    models.forEach((model) => {
      if (!modelsList) return;
      const li = document.createElement("li");
      li.className = "model-item";
      const titleWrap = document.createElement("div");
      const h4 = document.createElement("h4");
      h4.textContent = model.name;
      const small = document.createElement("small");
      small.textContent = `Best: ${model.best_weights ? "✅" : "❌"} | Last: ${model.last_weights ? "✅" : "❌"}`;
      titleWrap.appendChild(h4);
      titleWrap.appendChild(small);
      const actions = document.createElement("div");
      actions.className = "model-actions";
      if (model.best_weights) {
        const exp = document.createElement("button");
        exp.className = "btn btn-success";
        exp.type = "button";
        exp.textContent = "Export ONNX";
        exp.addEventListener("click", () =>
          exportModel(model.best_weights, "onnx"),
        );
        actions.appendChild(exp);
      }
      const met = document.createElement("button");
      met.className = "btn btn-sm btn-ghost";
      met.type = "button";
      met.textContent = "Val metrics";
      met.addEventListener("click", () => openModelMetrics(model.name));
      actions.appendChild(met);
      li.appendChild(titleWrap);
      li.appendChild(actions);
      modelsList.appendChild(li);
    });

    console.info(
      `loadModels: rendered ${models.length} model(s) into ${modelSelects.length} select(s)`,
    );
  } catch (error) {
    console.error("Error loading models:", error);
  }
}

async function exportModel(modelPath, format) {
  if (!confirm(`Export model to ${format.toUpperCase()}?`)) return;

  try {
    const response = await fetch("/api/export-model", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_path: modelPath,
        format: format,
      }),
    });

    const result = await response.json();

    if (result.success) {
      alert(`✅ Model exported successfully!\nPath: ${result.export_path}`);
      window.location.href = `/api/download/${result.export_path.split("/").pop()}`;
    } else {
      alert("❌ Export failed: " + result.error);
    }
  } catch (error) {
    alert("❌ Export failed: " + error.message);
  }
}

function formatMetric(x) {
  if (x == null || Number.isNaN(Number(x))) return "—";
  return Number(x).toFixed(4);
}

function metricsChip(label, value) {
  return `<div class="metrics-chip"><strong>${value}</strong><span>${label}</span></div>`;
}

function renderModelMetricsContent(data) {
  const parts = [];

  if (data.training_csv) {
    const t = data.training_csv;
    const last = t.last;
    const best = t.best;
    parts.push(`<div class="metrics-section">
      <h4>Training log (results.csv)</h4>
      <p class="metrics-hint">${t.epochs_logged} epoch(s). Best row is highest mAP50–95.</p>
      <p style="margin:6px 0 8px;font-weight:600">Last epoch ${last.epoch}</p>
      <div class="metrics-strip">
        ${metricsChip("Precision", formatMetric(last.precision))}
        ${metricsChip("Recall", formatMetric(last.recall))}
        ${metricsChip("mAP@0.5", formatMetric(last.mAP50))}
        ${metricsChip("mAP@0.5:0.95", formatMetric(last.mAP50_95))}
      </div>
      <p style="margin:12px 0 8px;font-weight:600">Best epoch ${best.epoch} (by mAP@0.5:0.95)</p>
      <div class="metrics-strip">
        ${metricsChip("Precision", formatMetric(best.precision))}
        ${metricsChip("Recall", formatMetric(best.recall))}
        ${metricsChip("mAP@0.5", formatMetric(best.mAP50))}
        ${metricsChip("mAP@0.5:0.95", formatMetric(best.mAP50_95))}
      </div>
    </div>`);
  } else {
    parts.push(`<div class="metrics-section">
      <h4>Training log (results.csv)</h4>
      <p class="metrics-hint">No results.csv in this run folder yet (training not finished or logs missing).</p>
    </div>`);
  }

  const v = data.validation;
  if (v && v.mean && !v.error) {
    const mean = v.mean;
    const rows = (v.per_class || [])
      .slice()
      .sort(
        (a, b) =>
          (Number(b.mAP50_95) || 0) - (Number(a.mAP50_95) || 0),
      );
    const tableRows = rows
      .map(
        (r) =>
          `<tr><td>${escapeHtml(r.class)}</td><td>${formatMetric(r.mAP50_95)}</td></tr>`,
      )
      .join("");
    parts.push(`<div class="metrics-section">
      <h4>Full validation pass (best.pt on val set)</h4>
      ${v.computed_at ? `<p class="metrics-hint">Cached: ${escapeHtml(v.computed_at)}</p>` : ""}
      <p class="metrics-hint">Mean precision and recall are macro-averaged across classes. Per-class values are mAP@0.5:0.95.</p>
      <div class="metrics-strip">
        ${metricsChip("Precision", formatMetric(mean.precision))}
        ${metricsChip("Recall", formatMetric(mean.recall))}
        ${metricsChip("mAP@0.5", formatMetric(mean.mAP50))}
        ${metricsChip("mAP@0.5:0.95", formatMetric(mean.mAP50_95))}
      </div>
      ${tableRows ? `<div class="metrics-table-wrap"><table class="metrics-table"><thead><tr><th>Class</th><th>mAP@0.5:0.95</th></tr></thead><tbody>${tableRows}</tbody></table></div>` : ""}
    </div>`);
  } else if (v && v.error) {
    parts.push(`<div class="metrics-section">
      <h4>Validation</h4>
      <p class="metrics-error">${escapeHtml(v.error)}</p>
    </div>`);
  } else {
    parts.push(`<div class="metrics-section">
      <h4>Full validation pass</h4>
      <p class="metrics-hint">Run validation once to compute P/R/mAP on your labeled val split (may take several minutes).</p>
    </div>`);
  }

  const canVal = !!data.can_validate;
  const hint = canVal
    ? "Uses best.pt and data.yaml from the original training dataset path."
    : "Need weights/best.pt and the dataset folder (with data.yaml) from train_config.json — e.g. if the dataset was moved, fix paths or run validation manually.";
  parts.push(`<div class="metrics-actions">
      <button type="button" class="btn btn-primary" id="modelMetricsRunVal" ${canVal ? "" : "disabled"}>Run / refresh validation</button>
      <span class="metrics-hint">${escapeHtml(hint)}</span>
    </div>`);

  return parts.join("");
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text == null ? "" : String(text);
  return div.innerHTML;
}

function setupModelMetricsModal() {
  const backdrop = document.getElementById("modelMetricsBackdrop");
  const closeBtn = document.getElementById("modelMetricsClose");
  if (!backdrop || !closeBtn) return;
  closeBtn.addEventListener("click", () => {
    backdrop.hidden = true;
  });
  backdrop.addEventListener("click", (e) => {
    if (e.target === backdrop) backdrop.hidden = true;
  });
}

async function openModelMetrics(runName) {
  const backdrop = document.getElementById("modelMetricsBackdrop");
  const body = document.getElementById("modelMetricsBody");
  const title = document.getElementById("modelMetricsTitle");
  if (!backdrop || !body || !title) return;
  backdrop.dataset.runName = runName;
  title.textContent = `Metrics · ${runName}`;
  backdrop.hidden = false;
  body.innerHTML = "<p>Loading…</p>";
  try {
    const r = await fetch(
      `/api/model-metrics/${encodeURIComponent(runName)}`,
    );
    const data = await r.json();
    if (!r.ok) {
      body.innerHTML = `<p class="metrics-error">${escapeHtml(data.error || r.statusText)}</p>`;
      return;
    }
    body.innerHTML = renderModelMetricsContent(data);
    const runBtn = document.getElementById("modelMetricsRunVal");
    runBtn?.addEventListener("click", () => runModelValidation());
  } catch (err) {
    body.innerHTML = `<p class="metrics-error">${escapeHtml(err.message)}</p>`;
  }
}

async function runModelValidation() {
  const backdrop = document.getElementById("modelMetricsBackdrop");
  const body = document.getElementById("modelMetricsBody");
  const runName = backdrop?.dataset.runName;
  if (!runName || !body) return;
  body.innerHTML = "<p>Running validation… This can take a while.</p>";
  try {
    const r = await fetch(
      `/api/model-metrics/${encodeURIComponent(runName)}/validate`,
      { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" },
    );
    const result = await r.json();
    if (!r.ok) {
      body.innerHTML = `<p class="metrics-error">${escapeHtml(result.error || r.statusText)}</p>`;
      return;
    }
    const refetch = await fetch(
      `/api/model-metrics/${encodeURIComponent(runName)}`,
    );
    const data = await refetch.json();
    if (!refetch.ok) {
      body.innerHTML = `<p class="metrics-error">${escapeHtml(data.error || refetch.statusText)}</p>`;
      return;
    }
    body.innerHTML = renderModelMetricsContent(data);
    document
      .getElementById("modelMetricsRunVal")
      ?.addEventListener("click", () => runModelValidation());
  } catch (err) {
    body.innerHTML = `<p class="metrics-error">${escapeHtml(err.message)}</p>`;
  }
}

if (typeof document !== "undefined") {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", setupModelMetricsModal);
  } else {
    setupModelMetricsModal();
  }
}
