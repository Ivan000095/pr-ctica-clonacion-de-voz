const tabs = document.querySelectorAll(".tab");
const panelTts = document.getElementById("panel-tts");
const panelClone = document.getElementById("panel-clone");
const form = document.getElementById("tts-form");
const textoInput = document.getElementById("texto");
const modeloSelect = document.getElementById("modelo-tts");
const refInput = document.getElementById("referencia");
const dropzone = document.getElementById("dropzone");
const fileLabel = document.getElementById("file-label");
const btnGenerate = document.getElementById("btn-generate");
const statusBadge = document.getElementById("status-badge");
const errorBox = document.getElementById("error-box");
const warningBox = document.getElementById("warning-box");
const resultBox = document.getElementById("result-box");
const resultMeta = document.getElementById("result-meta");
const audioPlayer = document.getElementById("audio-player");
const downloadLink = document.getElementById("download-link");
const historySection = document.getElementById("history-section");
const historyList = document.getElementById("history-list");

let currentMode = "tts";

function setMode(mode) {
  currentMode = mode;
  tabs.forEach((tab) => {
    const active = tab.dataset.mode === mode;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
  });
  panelTts.classList.toggle("hidden", mode !== "tts");
  panelClone.classList.toggle("hidden", mode !== "clone");
  clearAlerts();
}

tabs.forEach((tab) => {
  tab.addEventListener("click", () => setMode(tab.dataset.mode));
});

function clearAlerts() {
  errorBox.classList.add("hidden");
  errorBox.textContent = "";
  warningBox.classList.add("hidden");
  warningBox.textContent = "";
}

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.classList.remove("hidden");
}

function showWarnings(warnings) {
  if (!warnings || warnings.length === 0) return;
  warningBox.textContent = warnings.join(" ");
  warningBox.classList.remove("hidden");
}

async function loadStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const deviceLabel = data.gpu_name ? `GPU: ${data.gpu_name}` : `Dispositivo: ${data.device.toUpperCase()}`;
    if (statusBadge) {
      statusBadge.textContent = deviceLabel;
      statusBadge.classList.add("badge-ok");
    }

    modeloSelect.innerHTML = "";
    data.tts_models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.key;
      opt.textContent = m.label;
      modeloSelect.appendChild(opt);
    });
  } catch {
    if (statusBadge) {
      statusBadge.textContent = "Error de conexión";
    }
  }
}

refInput.addEventListener("change", () => {
  if (refInput.files.length > 0) {
    fileLabel.textContent = `Archivo seleccionado: ${refInput.files[0].name}`;
  }
});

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
  if (e.dataTransfer.files.length > 0) {
    refInput.files = e.dataTransfer.files;
    fileLabel.textContent = `Archivo seleccionado: ${e.dataTransfer.files[0].name}`;
  }
});

function addHistoryItem(item, texto) {
  historySection.classList.remove("hidden");
  const li = document.createElement("li");
  li.className = "history-item";

  const top = document.createElement("div");
  top.className = "history-top";
  const modeText = item.mode === "clone" ? "TTS + Clonación" : "Solo TTS";
  top.innerHTML = `<span><strong>${modeText}</strong> · ${item.duration_s}s</span><span>${item.generation_time_s}s de cómputo</span>`;

  const p = document.createElement("div");
  p.textContent = texto.length > 100 ? `${texto.slice(0, 100)}...` : texto;

  const audio = document.createElement("audio");
  audio.controls = true;
  audio.src = item.audio_url;

  li.appendChild(top);
  li.appendChild(p);
  li.appendChild(audio);
  historyList.prepend(li);
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  clearAlerts();

  const texto = textoInput.value.trim();
  if (!texto) {
    showError("Escribe un texto antes de generar el audio.");
    return;
  }

  const formData = new FormData();
  formData.append("texto", texto);

  let endpoint = "/api/tts";
  if (currentMode === "tts") {
    formData.append("modelo", modeloSelect.value);
  } else {
    endpoint = "/api/clone";
    formData.append("idioma", "es");
    if (refInput.files.length > 0) {
      formData.append("referencia", refInput.files[0]);
    } else {
      showError("Selecciona un audio de referencia.");
      return;
    }
  }

  btnGenerate.disabled = true;
  btnGenerate.textContent = "Generando audio...";

  try {
    const res = await fetch(endpoint, { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Error al generar el audio.");
    }

    showWarnings(data.warnings);
    audioPlayer.src = data.audio_url;
    downloadLink.href = data.audio_url;
    downloadLink.download = data.filename;
    resultMeta.textContent = `Duración: ${data.duration_s}s · Generado en ${data.generation_time_s}s`;
    resultBox.classList.remove("hidden");
    audioPlayer.play().catch(() => {});

    addHistoryItem(data, texto);
  } catch (err) {
    showError(err.message || "Ocurrió un error inesperado.");
  } finally {
    btnGenerate.disabled = false;
    btnGenerate.textContent = "Generar audio";
  }
});

loadStatus();
