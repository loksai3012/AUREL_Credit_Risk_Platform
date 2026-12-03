const statusMessage = document.querySelector("#status-message");
const trainButton = document.querySelector("#train-button");
const scoreButton = document.querySelector("#score-button");
const featureFields = document.querySelector("#feature-fields");
let modelMetadata = null;

async function requestJson(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...options.headers },
    ...options,
  });
  const body = await response.json();
  if (!response.ok) {
    throw new Error(body.detail || `Request failed (${response.status})`);
  }
  return body;
}

function showMessage(message, isError = false) {
  statusMessage.textContent = message;
  statusMessage.classList.toggle("error", isError);
}

function formatMetric(value) {
  return Number.isFinite(value) ? value.toFixed(3) : "—";
}

function renderMetrics(metadata) {
  modelMetadata = metadata;
  const metrics = metadata.metrics || {};
  document.querySelector("#metric-auc").textContent = formatMetric(metrics.roc_auc);
  document.querySelector("#metric-ap").textContent = formatMetric(metrics.average_precision);
  document.querySelector("#metric-brier").textContent = formatMetric(metrics.brier_score);
  document.querySelector("#metric-holdout").textContent =
    metadata.rows_test?.toLocaleString() || "—";
  document.querySelector("#model-detail").textContent =
    `${metadata.rows_total?.toLocaleString() || "—"} training rows · ` +
    `${metadata.data_mode || "unknown"} data`;
  const numeric = metadata.numeric_features || [];
  const categorical = metadata.categorical_features || [];
  const supported = [
    ...numeric.map((name) => ({ name, type: "number" })),
    ...categorical.map((name) => ({ name, type: "text" })),
  ].slice(0, 8);
  featureFields.replaceChildren();
  if (supported.length === 0) {
    featureFields.innerHTML = '<p class="muted">No supported model inputs found.</p>';
    scoreButton.disabled = true;
    return;
  }
  for (const feature of supported) {
    const wrapper = document.createElement("div");
    wrapper.className = "feature-field";
    const label = document.createElement("label");
    label.htmlFor = `feature-${feature.name}`;
    label.textContent = feature.name.replaceAll("_", " ").toLowerCase();
    const input = document.createElement("input");
    input.id = label.htmlFor;
    input.name = feature.name;
    input.type = feature.type;
    input.step = "any";
    input.autocomplete = "off";
    wrapper.append(label, input);
    featureFields.append(wrapper);
  }
  scoreButton.disabled = false;
}

async function refreshWorkspace() {
  try {
    const status = await requestJson("/api/status");
    const mode = status.mode === "synthetic" ? "Synthetic demo" : "Kaggle data";
    document.querySelector("#mode-label").textContent = mode;
    document.querySelector("#data-mode").textContent = mode;
    document.querySelector("#thread-count").textContent = status.max_threads;
    document.querySelector("#data-ready").textContent = status.dataset_ready
      ? "Prepared and ready"
      : "Dataset not generated";
    document.querySelector("#model-status").textContent = status.model_ready
      ? "Trained"
      : "Not trained";
    if (status.model_ready) {
      const metadata = await requestJson("/api/model/metrics");
      renderMetrics(metadata);
    } else {
      modelMetadata = null;
      featureFields.replaceChildren();
      featureFields.innerHTML = '<p class="muted">Train a model to see supported inputs.</p>';
      scoreButton.disabled = true;
    }
    showMessage("");
  } catch (error) {
    showMessage(error.message, true);
  }
}

trainButton.addEventListener("click", async () => {
  trainButton.disabled = true;
  trainButton.textContent = "Training…";
  showMessage("Training and holdout evaluation are running locally. This may take a moment.");
  try {
    const result = await requestJson("/api/model/train", { method: "POST" });
    renderMetrics(result);
    document.querySelector("#model-status").textContent = "Trained";
    document.querySelector("#data-ready").textContent = "Prepared and ready";
    showMessage("Training finished. Holdout metrics are shown above.");
  } catch (error) {
    showMessage(error.message, true);
  } finally {
    trainButton.disabled = false;
    trainButton.innerHTML = 'Train model <span aria-hidden="true">↗</span>';
  }
});

document.querySelector("#refresh-button").addEventListener("click", refreshWorkspace);
document.querySelector("#score-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!modelMetadata) return;
  const record = {};
  for (const [key, value] of new FormData(event.currentTarget).entries()) {
    if (value.trim() === "") continue;
    const feature = [...modelMetadata.numeric_features, ...modelMetadata.categorical_features]
      .find((name) => name === key);
    if (!feature) continue;
    record[key] = modelMetadata.numeric_features.includes(key) ? Number(value) : value;
  }
  scoreButton.disabled = true;
  document.querySelector("#score-message").textContent = "Calculating a demo estimate…";
  try {
    const result = await requestJson("/api/score", {
      method: "POST",
      body: JSON.stringify({ applicants: [record] }),
    });
    const score = result.scores[0];
    document.querySelector("#score-value").innerHTML =
      `${score.default_probability_percent.toFixed(2)}<small>%</small>`;
    const badge = document.querySelector("#risk-band");
    badge.textContent = `${score.risk_band} risk band`;
    badge.className = `risk-band ${score.risk_band}`;
    document.querySelector("#score-message").textContent =
      "Illustrative model output only. Do not use for a real credit decision.";
  } catch (error) {
    document.querySelector("#score-message").textContent = error.message;
  } finally {
    scoreButton.disabled = false;
  }
});

refreshWorkspace();
