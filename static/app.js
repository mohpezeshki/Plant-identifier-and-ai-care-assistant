const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const preview = document.getElementById("preview");
const dropzoneText = document.getElementById("dropzone-text");
const form = document.getElementById("upload-form");
const submitBtn = document.getElementById("submit-btn");
const statusBox = document.getElementById("status");
const stepsList = document.getElementById("steps");
const predictionsCard = document.getElementById("predictions-card");
const careCard = document.getElementById("care-card");

let selectedFile = null;

dropzone.addEventListener("click", () => fileInput.click());

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) {
    handleFile(e.dataTransfer.files[0]);
  }
});

fileInput.addEventListener("change", () => {
  if (fileInput.files.length) {
    handleFile(fileInput.files[0]);
  }
});

function handleFile(file) {
  if (!file.type.startsWith("image/")) {
    showStatus("Please select an image file.", true);
    return;
  }
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    preview.src = e.target.result;
    preview.hidden = false;
    dropzoneText.textContent = file.name;
  };
  reader.readAsDataURL(file);
  submitBtn.disabled = false;
  hideStatus();
}

function showStatus(message, isError = false, variant = null) {
  statusBox.textContent = message;
  statusBox.hidden = false;
  statusBox.classList.toggle("error", isError);
  statusBox.classList.toggle("warning", variant === "warning");
}

function hideStatus() {
  statusBox.hidden = true;
  statusBox.classList.remove("error", "warning");
}

function setStep(stepKey, state) {
  const li = stepsList.querySelector(`li[data-step="${stepKey}"]`);
  if (!li) return;
  li.classList.remove("pending", "active", "done", "error", "skipped");
  li.classList.add(state);
}

function resetSteps() {
  stepsList.hidden = false;
  ["upload", "identify", "care_plan"].forEach((key) => setStep(key, "pending"));
}

function failRemainingSteps() {
  ["upload", "identify", "care_plan"].forEach((key) => {
    const li = stepsList.querySelector(`li[data-step="${key}"]`);
    if (li.classList.contains("active")) setStep(key, "error");
  });
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!selectedFile) return;

  predictionsCard.hidden = true;
  careCard.hidden = true;
  submitBtn.disabled = true;
  hideStatus();
  resetSteps();
  setStep("upload", "active");

  const formData = new FormData();
  formData.append("image", selectedFile);
  formData.append("location", document.getElementById("location").value);

  try {
    const response = await fetch("/api/identify", { method: "POST", body: formData });

    if (!response.ok) {
      const errData = await response.json().catch(() => ({}));
      throw new Error(errData.detail || `Request failed (${response.status})`);
    }

    setStep("upload", "done");
    setStep("identify", "active");

    await consumeEventStream(response);
  } catch (err) {
    failRemainingSteps();
    showStatus(`Error: ${err.message}`, true);
  } finally {
    submitBtn.disabled = false;
  }
});

async function consumeEventStream(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const rawEvent = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      handleSseEvent(rawEvent);
    }
  }
}

function handleSseEvent(rawEvent) {
  let eventName = "message";
  const dataLines = [];
  for (const line of rawEvent.split("\n")) {
    if (line.startsWith("event:")) eventName = line.slice(6).trim();
    else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
  }
  if (!dataLines.length) return;
  const data = JSON.parse(dataLines.join("\n"));

  if (eventName === "predictions") {
    setStep("identify", "done");
    setStep("care_plan", "active");
    renderPredictions(data.predictions);
  } else if (eventName === "done") {
    setStep("care_plan", "done");
    renderPredictions(data.predictions);
    renderCarePlan(data.care_plan);
  } else if (eventName === "not_plant") {
    setStep("care_plan", "skipped");
    renderPredictions(data.predictions);
    showStatus(data.message, false, "warning");
  } else if (eventName === "error") {
    failRemainingSteps();
    showStatus(`Error: ${data.detail}`, true);
  }
}

function renderPredictions(predictions) {
  const predictionsList = document.getElementById("predictions-list");
  predictionsList.innerHTML = "";
  predictions.forEach(({ label, probability }) => {
    const pct = (probability * 100).toFixed(1);
    const li = document.createElement("li");
    li.innerHTML = `
      <span class="pred-label">${escapeHtml(label)}</span>
      <span class="pred-bar-track"><span class="pred-bar-fill" style="width:${pct}%"></span></span>
      <span class="pred-pct">${pct}%</span>
    `;
    predictionsList.appendChild(li);
  });
  predictionsCard.hidden = false;
}

function renderCarePlan(carePlan) {
  document.getElementById("species-common-name").textContent = carePlan.species_common_name || "";
  document.getElementById("species-scientific-name").textContent = carePlan.species_scientific_name || "";
  document.getElementById("confidence-note").textContent = carePlan.confidence_note || "";

  const toxicity = (carePlan.toxicity_to_pets || "uncertain").toLowerCase();
  const toxicityBadge = document.getElementById("toxicity-badge");
  toxicityBadge.textContent = `Toxicity to pets: ${toxicity}`;
  toxicityBadge.className = `badge ${toxicity}`;
  document.getElementById("toxicity-details").textContent = carePlan.toxicity_details || "";

  const tbody = document.getElementById("care-schedule-body");
  tbody.innerHTML = "";
  (carePlan.care_schedule || []).forEach((entry) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${escapeHtml(entry.day_range || "")}</td>
      <td>${escapeHtml(entry.watering || "")}</td>
      <td>${escapeHtml(entry.light || "")}</td>
      <td>${escapeHtml(entry.notes || "")}</td>
    `;
    tbody.appendChild(tr);
  });

  document.getElementById("season-notes").textContent = carePlan.season_specific_notes || "";

  careCard.hidden = false;
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}
