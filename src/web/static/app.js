import {
  ApiError,
  downloadMeetingExport,
  enrollVoice,
  fetchMeetingDetail,
  fetchMeetingExport,
  fetchMeetings,
  fetchStatus,
  startRecording,
  stopRecording,
} from "./api.js";
import {
  applyVoiceRename,
  canStartNewTranscription,
  createInitialState,
  formatDeviceMode,
  formatElapsed,
  formatMeetingDate,
  mergeSegments,
  resetLiveSession,
  shouldAutoScroll,
  upsertVoice,
} from "./state.js";
import { ResilientWebSocketClient } from "./ws.js";

const STATE_LABELS = {
  idle: "Parado",
  recording: "Gravando",
  stopping: "Processando",
  error: "Erro",
};

const WS_LABELS = {
  connected: "Conectado",
  reconnecting: "Reconectando...",
  disconnected: "Desconectado",
};

let state = createInitialState();
let recordingActionPending = false;
let newTranscriptionPending = false;
let dismissedLiveMeetingId = null;
let saveWavInitialized = false;
let captureMicInitialized = false;
let autoScrollEnabled = true;
let hasUnseenSegments = false;
let timerIntervalId = null;
let timerAnchorMs = null;
let reconnectAttempt = 0;
let exportPreviewMode = "off";
let exportPreviewToken = 0;
let meetingsLoadToken = 0;
let meetingDetailToken = 0;
let notificationCounter = 0;

// Preserve user input focus and drafts across live WS updates.
const voiceDrafts = new Map();
const editingVoiceKeys = new Set();
const savingVoiceKeys = new Set();
const voiceErrors = new Map();

const dom = {
  statusBadge: document.getElementById("status-badge"),
  statusLabel: document.getElementById("status-label"),
  elapsedTime: document.getElementById("elapsed-time"),
  deviceMode: document.getElementById("device-mode"),
  sinkChip: document.getElementById("sink-chip"),
  sinkName: document.getElementById("sink-name"),
  sourceChip: document.getElementById("source-chip"),
  sourceName: document.getElementById("source-name"),
  wsBadge: document.getElementById("ws-badge"),
  wsLabel: document.getElementById("ws-label"),

  bannersContainer: document.getElementById("banners-container"),
  notificationsContainer: document.getElementById("notifications-container"),

  tabs: Array.from(document.querySelectorAll('[role="tab"]')),
  panels: {
    live: document.getElementById("panel-live"),
    meetings: document.getElementById("panel-meetings"),
    export: document.getElementById("panel-export"),
  },

  titleInput: document.getElementById("meeting-title-input"),
  saveWavToggle: document.getElementById("save-wav-toggle"),
  captureMicToggle: document.getElementById("capture-mic-toggle"),
  btnRecord: document.getElementById("btn-record"),
  btnStop: document.getElementById("btn-stop"),
  btnNewTranscription: document.getElementById("btn-new-transcription"),
  liveMeetingMeta: document.getElementById("live-meeting-meta"),

  liveSegmentCount: document.getElementById("live-segment-count"),
  liveTranscriptList: document.getElementById("live-transcript-list"),
  btnScrollBottom: document.getElementById("btn-scroll-bottom"),

  voicesDegradedNote: document.getElementById("voices-degraded-note"),
  voicesList: document.getElementById("voices-list"),

  meetingsCount: document.getElementById("meetings-count"),
  btnRefreshMeetings: document.getElementById("btn-refresh-meetings"),
  meetingsListState: document.getElementById("meetings-list-state"),
  meetingsList: document.getElementById("meetings-list"),

  meetingDetailEmpty: document.getElementById("meeting-detail-empty"),
  meetingDetailContent: document.getElementById("meeting-detail-content"),
  detailTitle: document.getElementById("detail-title"),
  detailMeta: document.getElementById("detail-meta"),
  btnDetailExportTxt: document.getElementById("btn-detail-export-txt"),
  btnDetailExportMd: document.getElementById("btn-detail-export-md"),
  detailVoicesSection: document.getElementById("detail-voices-section"),
  detailVoicesList: document.getElementById("detail-voices-list"),
  detailTranscriptList: document.getElementById("detail-transcript-list"),

  btnRefreshExport: document.getElementById("btn-refresh-export"),
  exportSelect: document.getElementById("export-meeting-select"),
  btnDownloadTxt: document.getElementById("btn-download-txt"),
  btnDownloadMd: document.getElementById("btn-download-md"),
  previewButtons: Array.from(document.querySelectorAll("[data-preview-mode]")),
  exportPreviewBox: document.getElementById("export-preview-box"),
  exportPreviewStatus: document.getElementById("export-preview-status"),
  exportPreviewContent: document.getElementById("export-preview-content"),
};

function makeVoiceKey(scope, meetingId, voiceId) {
  return `${scope}:${meetingId ?? "none"}:${voiceId}`;
}

function clearLiveVoiceUiState() {
  for (const key of Array.from(voiceDrafts.keys())) {
    if (key.startsWith("live:")) {
      voiceDrafts.delete(key);
    }
  }
  for (const key of Array.from(editingVoiceKeys)) {
    if (key.startsWith("live:")) {
      editingVoiceKeys.delete(key);
    }
  }
  for (const key of Array.from(savingVoiceKeys)) {
    if (key.startsWith("live:")) {
      savingVoiceKeys.delete(key);
    }
  }
  for (const key of Array.from(voiceErrors.keys())) {
    if (key.startsWith("live:")) {
      voiceErrors.delete(key);
    }
  }
}

function isDismissedMeeting(meetingId) {
  return (
    dismissedLiveMeetingId !== null &&
    meetingId !== null &&
    meetingId !== undefined &&
    Number(meetingId) === Number(dismissedLiveMeetingId)
  );
}

function getErrorMessage(error, fallback = "Ocorreu um erro inesperado.") {
  if (error instanceof ApiError || error instanceof Error) {
    return error.message || fallback;
  }
  return fallback;
}

function notify(message, { level = "info", title = "", autoHideMs = 6000 } = {}) {
  notificationCounter += 1;
  const item = document.createElement("div");
  item.className = `notification notification-${level}`;
  item.setAttribute("role", level === "error" ? "alert" : "status");
  item.dataset.notificationId = String(notificationCounter);

  const body = document.createElement("div");
  body.className = "alert-body";
  if (title) {
    const titleEl = document.createElement("span");
    titleEl.className = "alert-title";
    titleEl.textContent = title;
    body.appendChild(titleEl);
  }
  const msgEl = document.createElement("span");
  msgEl.textContent = message;
  body.appendChild(msgEl);

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "alert-close";
  closeBtn.setAttribute("aria-label", "Fechar aviso");
  closeBtn.textContent = "×";
  closeBtn.addEventListener("click", () => item.remove());

  item.appendChild(body);
  item.appendChild(closeBtn);
  dom.notificationsContainer.prepend(item);

  // Keep notifications stack compact.
  while (dom.notificationsContainer.children.length > 4) {
    dom.notificationsContainer.lastElementChild?.remove();
  }

  if (autoHideMs > 0) {
    setTimeout(() => {
      if (item.isConnected) {
        item.remove();
      }
    }, autoHideMs);
  }
}

function renderBanners() {
  const banners = [];
  const { status, wsState } = state;

  if (wsState === "reconnecting") {
    banners.push({
      level: "warning",
      title: "Conexão ao vivo interrompida",
      text: `Tentando reconectar automaticamente ao servidor local (tentativa ${reconnectAttempt})...`,
    });
  } else if (wsState === "disconnected") {
    banners.push({
      level: "warning",
      title: "WebSocket desconectado",
      text: "Aguardando conexão com o servidor local para receber transcrições em tempo real.",
    });
  }

  if (status.database_available === false) {
    banners.push({
      level: "error",
      title: "Banco de dados indisponível",
      text:
        status.last_error ||
        "Não foi possível conectar ao PostgreSQL. Gravação, histórico e exportação ficam indisponíveis até o banco voltar.",
    });
  }

  if (status.fell_back_to_cpu) {
    banners.push({
      level: "warning",
      title: "Fallback para CPU ativo",
      text: "A GPU (CUDA) não estava disponível; a transcrição está operando em CPU.",
    });
  }

  if (status.diarization_status === "degraded" || status.hf_token_configured === false) {
    banners.push({
      level: "info",
      title: "Identificação de vozes em modo degradado",
      text:
        status.hf_token_configured === false
          ? "HF_TOKEN não configurado. As falas serão transcritas normalmente sem separação automática de falantes."
          : "Diarização indisponível nesta sessão. As falas seguem sendo transcritas sem separação de falantes.",
    });
  }

  if (status.capture_mic && status.mic_status === "unavailable") {
    banners.push({
      level: "warning",
      title: "Microfone indisponível",
      text: "Não foi possível capturar o microfone padrão no PipeWire. A gravação segue normalmente com o áudio do sistema.",
    });
  }

  if (status.state === "error" && status.last_error && status.database_available !== false) {
    banners.push({
      level: "error",
      title: "Erro na sessão de gravação",
      text: status.last_error,
    });
  }

  const fragment = document.createDocumentFragment();
  for (const b of banners) {
    const el = document.createElement("div");
    el.className = `banner banner-${b.level}`;
    el.setAttribute("role", b.level === "error" ? "alert" : "status");

    const body = document.createElement("div");
    body.className = "alert-body";

    const titleEl = document.createElement("span");
    titleEl.className = "alert-title";
    titleEl.textContent = b.title;

    const textEl = document.createElement("span");
    textEl.textContent = b.text;

    body.appendChild(titleEl);
    body.appendChild(textEl);
    el.appendChild(body);
    fragment.appendChild(el);
  }

  dom.bannersContainer.replaceChildren(fragment);
}

function syncElapsedTimer() {
  if (state.status.state === "recording") {
    const baseSeconds = Number(state.status.elapsed_s) || 0;
    timerAnchorMs = Date.now() - baseSeconds * 1000;
    dom.elapsedTime.textContent = formatElapsed(baseSeconds);

    if (timerIntervalId === null) {
      timerIntervalId = setInterval(() => {
        if (state.status.state !== "recording" || timerAnchorMs === null) {
          return;
        }
        const elapsed = Math.max(0, (Date.now() - timerAnchorMs) / 1000);
        dom.elapsedTime.textContent = formatElapsed(elapsed);
      }, 500);
    }
  } else {
    if (timerIntervalId !== null) {
      clearInterval(timerIntervalId);
      timerIntervalId = null;
    }
    timerAnchorMs = null;
    dom.elapsedTime.textContent = formatElapsed(state.status.elapsed_s);
  }
}

function renderHeader() {
  const { status, wsState } = state;
  const recordingState = status.state || "idle";

  dom.statusBadge.dataset.state = recordingState;
  dom.statusLabel.textContent = STATE_LABELS[recordingState] || recordingState;

  dom.deviceMode.textContent = formatDeviceMode(status.device, {
    whisperModel: status.whisper_model,
    fellBackToCpu: status.fell_back_to_cpu,
  });

  if (status.sink && (status.sink.description || status.sink.node_name)) {
    dom.sinkChip.hidden = false;
    dom.sinkName.textContent = status.sink.description || status.sink.node_name;
    dom.sinkChip.title = `Dispositivo de áudio: ${status.sink.description || status.sink.node_name}`;
  } else {
    dom.sinkChip.hidden = true;
  }

  if (
    status.capture_mic &&
    status.mic_status === "active" &&
    status.source &&
    (status.source.description || status.source.node_name)
  ) {
    const sourceLabel = status.source.description || status.source.node_name;
    dom.sourceChip.hidden = false;
    dom.sourceName.textContent = sourceLabel;
    dom.sourceChip.title = `Microfone: ${sourceLabel}`;
  } else {
    dom.sourceChip.hidden = true;
  }

  dom.wsBadge.dataset.ws = wsState;
  dom.wsLabel.textContent = WS_LABELS[wsState] || wsState;

  syncElapsedTimer();
}

function renderControls() {
  const { status, liveMeetingId, liveMeetingTitle, liveMeetingWavPath } = state;
  const isRecording = status.state === "recording";
  const isStopping = status.state === "stopping";
  const dbUnavailable = status.database_available === false;

  dom.btnRecord.disabled = recordingActionPending || isRecording || isStopping || dbUnavailable;
  dom.btnStop.disabled = recordingActionPending || !isRecording;
  dom.btnNewTranscription.disabled = !canStartNewTranscription(state, { recordingActionPending });
  dom.btnNewTranscription.textContent = newTranscriptionPending
    ? "Salvando..."
    : "Nova transcrição";
  dom.btnNewTranscription.setAttribute("aria-busy", String(newTranscriptionPending));
  dom.titleInput.disabled = isRecording || isStopping || recordingActionPending;
  dom.saveWavToggle.disabled = isRecording || isStopping || recordingActionPending;
  dom.captureMicToggle.disabled = isRecording || isStopping || recordingActionPending;

  if (liveMeetingId !== null) {
    dom.liveMeetingMeta.hidden = false;
    const parts = [];
    const label = isRecording ? "Gravando:" : isStopping ? "Finalizando:" : "Última reunião:";
    parts.push(`${label} ${liveMeetingTitle || `Reunião #${liveMeetingId}`} (#${liveMeetingId})`);
    if (liveMeetingWavPath) {
      parts.push(`WAV: ${liveMeetingWavPath}`);
    }
    const fragment = document.createDocumentFragment();
    for (const part of parts) {
      const span = document.createElement("span");
      span.textContent = part;
      fragment.appendChild(span);
    }
    dom.liveMeetingMeta.replaceChildren(fragment);
  } else {
    dom.liveMeetingMeta.hidden = true;
    dom.liveMeetingMeta.replaceChildren();
  }
}

function segmentDomKey(segment, index) {
  if (segment.id !== undefined && segment.id !== null && segment.id !== "") {
    return `id:${segment.id}`;
  }
  return `idx:${index}:${segment.t_ini ?? ""}`;
}

function getSegmentParts(segment) {
  const mmss =
    typeof segment.mm_ss === "string" && segment.mm_ss.trim()
      ? segment.mm_ss.trim()
      : formatElapsed(segment.t_ini);
  const speaker =
    (typeof segment.speaker_name === "string" && segment.speaker_name.trim()) ||
    (typeof segment.t_falante === "string" && segment.t_falante.trim()) ||
    (typeof segment.voice_id === "string" && segment.voice_id.trim()) ||
    "Desconhecido";
  const text =
    typeof segment.texto === "string"
      ? segment.texto
      : typeof segment.text === "string"
        ? segment.text
        : "";
  return { mmss, speaker, text };
}

function buildSegmentElement(segment, domKey) {
  const row = document.createElement("div");
  row.className = "segment-row";
  row.dataset.segmentKey = domKey;
  if (segment.id !== undefined && segment.id !== null) {
    row.dataset.segmentId = String(segment.id);
  }

  const { mmss, speaker, text } = getSegmentParts(segment);

  const line = document.createElement("p");
  line.className = "segment-line";

  const tsSpan = document.createElement("span");
  tsSpan.className = "segment-time";
  tsSpan.textContent = `[${mmss}] `;

  const speakerSpan = document.createElement("span");
  speakerSpan.className = "segment-speaker";
  speakerSpan.textContent = `${speaker}: `;

  const textSpan = document.createElement("span");
  textSpan.className = "segment-text";
  textSpan.textContent = text;

  line.appendChild(tsSpan);
  line.appendChild(speakerSpan);
  line.appendChild(textSpan);
  row.appendChild(line);
  return row;
}

function updateSegmentElement(row, segment) {
  const { mmss, speaker, text } = getSegmentParts(segment);
  const tsSpan = row.querySelector(".segment-time");
  const speakerSpan = row.querySelector(".segment-speaker");
  const textSpan = row.querySelector(".segment-text");

  const nextTs = `[${mmss}] `;
  const nextSpeaker = `${speaker}: `;
  if (tsSpan && tsSpan.textContent !== nextTs) {
    tsSpan.textContent = nextTs;
  }
  if (speakerSpan && speakerSpan.textContent !== nextSpeaker) {
    speakerSpan.textContent = nextSpeaker;
  }
  if (textSpan && textSpan.textContent !== text) {
    textSpan.textContent = text;
  }
}

function renderSegmentList(container, segments, emptyMessage) {
  if (!Array.isArray(segments) || segments.length === 0) {
    const existingEmpty = container.firstElementChild;
    if (
      container.children.length === 1 &&
      existingEmpty &&
      existingEmpty.classList.contains("transcript-empty")
    ) {
      if (existingEmpty.textContent !== emptyMessage) {
        existingEmpty.textContent = emptyMessage;
      }
      return;
    }
    const empty = document.createElement("div");
    empty.className = "transcript-empty";
    empty.textContent = emptyMessage;
    container.replaceChildren(empty);
    return;
  }

  const emptyPlaceholder = container.querySelector(".transcript-empty");
  if (emptyPlaceholder) {
    emptyPlaceholder.remove();
  }

  const existingByKey = new Map();
  for (const child of Array.from(container.children)) {
    if (child.dataset && child.dataset.segmentKey) {
      existingByKey.set(child.dataset.segmentKey, child);
    }
  }

  const activeKeys = new Set();
  segments.forEach((seg, index) => {
    const key = segmentDomKey(seg, index);
    activeKeys.add(key);

    let row = existingByKey.get(key);
    if (!row) {
      row = buildSegmentElement(seg, key);
    } else {
      updateSegmentElement(row, seg);
    }

    const currentAtIndex = container.children[index];
    if (currentAtIndex !== row) {
      container.insertBefore(row, currentAtIndex || null);
    }
  });

  for (const [key, node] of existingByKey.entries()) {
    if (!activeKeys.has(key)) {
      node.remove();
    }
  }
}

function updateScrollButton() {
  const showButton = !autoScrollEnabled && (hasUnseenSegments || state.liveSegments.length > 0);
  dom.btnScrollBottom.hidden = !showButton;
}

function renderLiveTranscript({ newSegmentArrived = false } = {}) {
  const container = dom.liveTranscriptList;
  const count = state.liveSegments.length;
  dom.liveSegmentCount.textContent =
    count === 1 ? "1 fala registrada" : `${count} falas registradas`;

  const emptyMessage =
    state.status.state === "recording"
      ? "Ouvindo áudio... as falas transcritas aparecerão aqui."
      : "Clique em Gravar para iniciar a transcrição ao vivo.";

  const previousScrollTop = container.scrollTop;
  renderSegmentList(container, state.liveSegments, emptyMessage);

  if (autoScrollEnabled) {
    container.scrollTop = container.scrollHeight;
    hasUnseenSegments = false;
  } else {
    container.scrollTop = previousScrollTop;
    if (newSegmentArrived) {
      hasUnseenSegments = true;
    }
  }
  updateScrollButton();
}

function buildVoiceCardContent(card, voice, { scope, meetingId }) {
  const voiceKey = makeVoiceKey(scope, meetingId, voice.voice_id);
  const isEditing = editingVoiceKeys.has(voiceKey);
  const isNew = !voice.is_enrolled;
  const showForm = isNew || isEditing;
  const isSaving = savingVoiceKeys.has(voiceKey);
  const errorText = voiceErrors.get(voiceKey) || "";

  card.className = `voice-card${isNew ? " is-new" : ""}`;
  card.dataset.voiceKey = voiceKey;
  card.dataset.voiceMode = showForm ? "form" : "view";
  card.dataset.voiceName = voice.speaker_name || voice.voice_id;

  const top = document.createElement("div");
  top.className = "voice-card-top";

  const identity = document.createElement("div");
  identity.className = "voice-identity";

  const nameEl = document.createElement("span");
  nameEl.className = "voice-name";
  nameEl.textContent = voice.speaker_name || voice.voice_id;
  identity.appendChild(nameEl);

  const metaEl = document.createElement("span");
  metaEl.className = "voice-id-meta";
  const samples = Number(voice.sample_count) || 0;
  metaEl.textContent =
    voice.is_enrolled && voice.speaker_name !== voice.voice_id
      ? `${voice.voice_id}${samples > 0 ? ` · ${samples} amostras` : ""}`
      : samples > 0
        ? `${samples} amostras`
        : voice.voice_id;
  identity.appendChild(metaEl);

  const badge = document.createElement("span");
  badge.className = `voice-badge ${isNew ? "voice-badge-new" : "voice-badge-enrolled"}`;
  badge.textContent = isNew ? "Nova voz" : "Identificada";

  top.appendChild(identity);
  top.appendChild(badge);

  const fragment = document.createDocumentFragment();
  fragment.appendChild(top);

  if (showForm) {
    if (isNew) {
      const prompt = document.createElement("p");
      prompt.className = "voice-prompt";
      prompt.textContent = "Quem é este?";
      fragment.appendChild(prompt);
    }

    const form = document.createElement("form");
    form.className = "voice-form";

    const input = document.createElement("input");
    input.type = "text";
    input.className = "text-input";
    input.placeholder = "Digite o nome...";
    input.autocomplete = "off";
    input.maxLength = 120;
    input.setAttribute("aria-label", `Nome para ${voice.voice_id}`);
    input.disabled = isSaving;

    if (voiceDrafts.has(voiceKey)) {
      input.value = voiceDrafts.get(voiceKey);
    } else if (isEditing && voice.is_enrolled) {
      input.value = voice.display_name || voice.speaker_name || "";
    }

    input.addEventListener("input", () => {
      voiceDrafts.set(voiceKey, input.value);
      if (voiceErrors.has(voiceKey)) {
        voiceErrors.delete(voiceKey);
        const existingErr = card.querySelector(".voice-error");
        if (existingErr) {
          existingErr.remove();
        }
      }
    });

    input.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && isEditing) {
        event.preventDefault();
        editingVoiceKeys.delete(voiceKey);
        voiceDrafts.delete(voiceKey);
        voiceErrors.delete(voiceKey);
        reRenderVoicesForScope(scope);
      }
    });

    const saveBtn = document.createElement("button");
    saveBtn.type = "submit";
    saveBtn.className = "btn btn-primary btn-sm";
    saveBtn.textContent = isSaving ? "Salvando..." : "Salvar";
    saveBtn.disabled = isSaving;

    form.appendChild(input);
    form.appendChild(saveBtn);

    if (isEditing) {
      const cancelBtn = document.createElement("button");
      cancelBtn.type = "button";
      cancelBtn.className = "btn btn-secondary btn-sm";
      cancelBtn.textContent = "Cancelar";
      cancelBtn.disabled = isSaving;
      cancelBtn.addEventListener("click", () => {
        editingVoiceKeys.delete(voiceKey);
        voiceDrafts.delete(voiceKey);
        voiceErrors.delete(voiceKey);
        reRenderVoicesForScope(scope);
      });
      form.appendChild(cancelBtn);
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      await handleVoiceSave({ scope, meetingId, voiceId: voice.voice_id, rawName: input.value });
    });

    fragment.appendChild(form);
  } else {
    const actionsRow = document.createElement("div");
    actionsRow.className = "voice-form";

    const editBtn = document.createElement("button");
    editBtn.type = "button";
    editBtn.className = "btn btn-secondary btn-sm";
    editBtn.textContent = "Editar nome";
    editBtn.addEventListener("click", () => {
      editingVoiceKeys.add(voiceKey);
      voiceDrafts.set(voiceKey, voice.display_name || voice.speaker_name || "");
      voiceErrors.delete(voiceKey);
      reRenderVoicesForScope(scope);
      const createdInput = card.querySelector("input");
      if (createdInput) {
        createdInput.focus();
        createdInput.select();
      }
    });

    actionsRow.appendChild(editBtn);
    fragment.appendChild(actionsRow);
  }

  if (errorText) {
    const errEl = document.createElement("p");
    errEl.className = "voice-error";
    errEl.textContent = errorText;
    fragment.appendChild(errEl);
  }

  card.replaceChildren(fragment);
}

/**
 * Reconciles voice cards incrementally so an active <input> keeps focus and
 * unsaved text when new WebSocket segments or voices arrive.
 */
function renderVoicesInto(container, voices, { scope, meetingId, emptyMessage }) {
  const validVoices = Array.isArray(voices) ? voices.filter((v) => v && v.voice_id) : [];

  if (validVoices.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = emptyMessage;
    container.replaceChildren(empty);
    return;
  }

  // Remove empty state placeholder if present.
  const emptyPlaceholder = container.querySelector(".empty-state");
  if (emptyPlaceholder) {
    emptyPlaceholder.remove();
  }

  const existingByKey = new Map();
  for (const child of Array.from(container.children)) {
    if (child.dataset && child.dataset.voiceKey) {
      existingByKey.set(child.dataset.voiceKey, child);
    }
  }

  const activeKeys = new Set();
  validVoices.forEach((voice, index) => {
    const voiceKey = makeVoiceKey(scope, meetingId, voice.voice_id);
    activeKeys.add(voiceKey);

    const isEditing = editingVoiceKeys.has(voiceKey);
    const isNew = !voice.is_enrolled;
    const desiredMode = isNew || isEditing ? "form" : "view";
    const isSaving = savingVoiceKeys.has(voiceKey);

    let card = existingByKey.get(voiceKey);
    if (!card) {
      card = document.createElement("div");
      buildVoiceCardContent(card, voice, { scope, meetingId });
    } else {
      const hasFocusedInput =
        desiredMode === "form" &&
        card.dataset.voiceMode === "form" &&
        !isSaving &&
        card.contains(document.activeElement) &&
        document.activeElement?.tagName === "INPUT";

      if (hasFocusedInput) {
        // Update metadata and validation error in place without disturbing focus or caret.
        const metaEl = card.querySelector(".voice-id-meta");
        if (metaEl) {
          const samples = Number(voice.sample_count) || 0;
          metaEl.textContent = samples > 0 ? `${samples} amostras` : voice.voice_id;
        }
        const errorText = voiceErrors.get(voiceKey) || "";
        let errEl = card.querySelector(".voice-error");
        if (errorText) {
          if (!errEl) {
            errEl = document.createElement("p");
            errEl.className = "voice-error";
            card.appendChild(errEl);
          }
          errEl.textContent = errorText;
        } else if (errEl) {
          errEl.remove();
        }
      } else {
        const hasRenderedError = Boolean(card.querySelector(".voice-error"));
        const needsRebuild =
          card.dataset.voiceMode !== desiredMode ||
          card.dataset.voiceName !== (voice.speaker_name || voice.voice_id) ||
          isSaving ||
          voiceErrors.has(voiceKey) ||
          hasRenderedError ||
          desiredMode === "view";

        if (needsRebuild) {
          buildVoiceCardContent(card, voice, { scope, meetingId });
        }
      }
    }

    const currentAtIndex = container.children[index];
    if (currentAtIndex !== card) {
      container.insertBefore(card, currentAtIndex || null);
    }
  });

  for (const [key, node] of existingByKey.entries()) {
    if (!activeKeys.has(key)) {
      node.remove();
    }
  }
}

function renderLiveVoices() {
  const degraded =
    state.status.diarization_status === "degraded" || state.status.hf_token_configured === false;

  if (degraded) {
    dom.voicesDegradedNote.hidden = false;
    dom.voicesDegradedNote.textContent =
      state.status.hf_token_configured === false
        ? "Modo degradado: HF_TOKEN não configurado. As falas continuam sendo transcritas sem identificação de vozes."
        : "Modo degradado: diarização indisponível nesta sessão.";
  } else {
    dom.voicesDegradedNote.hidden = true;
    dom.voicesDegradedNote.textContent = "";
  }

  const emptyMessage = degraded
    ? "Nenhuma voz disponível no modo degradado."
    : state.liveMeetingId !== null
      ? "Aguardando detecção de vozes nesta reunião..."
      : "As vozes detectadas aparecerão aqui durante a gravação.";

  renderVoicesInto(dom.voicesList, state.liveVoices, {
    scope: "live",
    meetingId: state.liveMeetingId,
    emptyMessage,
  });
}

function reRenderVoicesForScope(scope) {
  if (scope === "live") {
    renderLiveVoices();
  } else if (scope === "detail") {
    renderMeetingDetailVoices();
  }
}

function clearVoiceUiState(meetingId, voiceIds) {
  for (const rawId of voiceIds) {
    if (!rawId) {
      continue;
    }
    for (const scope of ["live", "detail"]) {
      const key = makeVoiceKey(scope, meetingId, rawId);
      editingVoiceKeys.delete(key);
      voiceDrafts.delete(key);
      voiceErrors.delete(key);
      savingVoiceKeys.delete(key);
    }
  }
}

async function handleVoiceSave({ scope, meetingId, voiceId, rawName }) {
  const voiceKey = makeVoiceKey(scope, meetingId, voiceId);
  const trimmed = String(rawName || "").trim();

  if (!trimmed) {
    voiceErrors.set(voiceKey, "Informe um nome válido.");
    reRenderVoicesForScope(scope);
    return;
  }

  if (meetingId === null || meetingId === undefined) {
    voiceErrors.set(voiceKey, "Nenhuma reunião associada para renomear esta voz.");
    reRenderVoicesForScope(scope);
    return;
  }

  savingVoiceKeys.add(voiceKey);
  voiceErrors.delete(voiceKey);
  reRenderVoicesForScope(scope);

  try {
    const result = await enrollVoice(meetingId, voiceId, trimmed);
    const resolvedMeetingId = result.meeting_id ?? meetingId;
    const resolvedName = result.speaker_name || result.display_name || trimmed;
    const isMerged = Boolean(result.merged && result.merged_from_voice_id);
    const targetVoiceId =
      (isMerged ? result.merged_into_voice_id : null) || result.voice_id || voiceId;

    clearVoiceUiState(resolvedMeetingId, [
      voiceId,
      result.voice_id,
      result.merged_from_voice_id,
      result.merged_into_voice_id,
    ]);

    state = applyVoiceRename(state, {
      meetingId: resolvedMeetingId,
      voiceId: targetVoiceId,
      newName: resolvedName,
      mergedFromVoiceId: isMerged ? result.merged_from_voice_id : null,
      mergedIntoVoiceId: isMerged ? targetVoiceId : null,
      targetVoice: isMerged ? result.target_voice || null : null,
    });

    renderLiveTranscript();
    renderLiveVoices();
    renderMeetingDetail();

    const updatedCount = Number(result.updated_segments) || 0;
    const suffix = updatedCount > 0 ? ` (${updatedCount} falas atualizadas)` : "";
    notify(
      isMerged
        ? `${result.merged_from_voice_id} mesclada com ${resolvedName}${suffix}.`
        : `${voiceId} identificada como ${resolvedName}${suffix}.`,
      { level: "success", autoHideMs: 4000 },
    );
  } catch (error) {
    voiceErrors.set(voiceKey, getErrorMessage(error, "Falha ao salvar o nome da voz."));
    notify(getErrorMessage(error, "Não foi possível salvar o nome da voz."), {
      level: "error",
      title: "Erro ao renomear voz",
    });
  } finally {
    savingVoiceKeys.delete(voiceKey);
    reRenderVoicesForScope(scope);
  }
}

function renderMeetingsList() {
  const { meetings, meetingsLoading, meetingsError, selectedMeetingId } = state;

  if (meetingsLoading) {
    dom.meetingsCount.textContent = "Carregando...";
    dom.meetingsListState.hidden = false;
    dom.meetingsListState.className = "state-box";
    dom.meetingsListState.textContent = "Carregando reuniões salvas...";
    dom.meetingsList.replaceChildren();
    return;
  }

  if (meetingsError) {
    dom.meetingsCount.textContent = "Erro ao carregar";
    dom.meetingsListState.hidden = false;
    dom.meetingsListState.className = "state-box is-error";
    const msg = document.createElement("span");
    msg.textContent = meetingsError;
    const retryBtn = document.createElement("button");
    retryBtn.type = "button";
    retryBtn.className = "btn btn-secondary btn-sm";
    retryBtn.textContent = "Tentar novamente";
    retryBtn.addEventListener("click", () => {
      void loadMeetingsList();
    });
    dom.meetingsListState.replaceChildren(msg, retryBtn);
    dom.meetingsList.replaceChildren();
    return;
  }

  dom.meetingsCount.textContent =
    meetings.length === 1 ? "1 reunião salva" : `${meetings.length} reuniões salvas`;

  if (meetings.length === 0) {
    dom.meetingsListState.hidden = false;
    dom.meetingsListState.className = "state-box";
    dom.meetingsListState.textContent = "Nenhuma reunião salva ainda.";
    dom.meetingsList.replaceChildren();
    return;
  }

  dom.meetingsListState.hidden = true;
  dom.meetingsListState.replaceChildren();

  const fragment = document.createDocumentFragment();
  for (const meeting of meetings) {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `meeting-item-btn${
      Number(selectedMeetingId) === Number(meeting.id) ? " is-selected" : ""
    }`;
    btn.dataset.meetingId = String(meeting.id);

    const title = document.createElement("span");
    title.className = "meeting-item-title";
    title.textContent = meeting.titulo || `Reunião #${meeting.id}`;

    const meta = document.createElement("span");
    meta.className = "meeting-item-meta";
    const segCount = Number(meeting.segment_count) || 0;
    const segLabel = segCount === 1 ? "1 fala" : `${segCount} falas`;
    meta.textContent = `${formatMeetingDate(meeting.data)} · ${segLabel}`;

    btn.appendChild(title);
    btn.appendChild(meta);
    btn.addEventListener("click", () => {
      void selectMeeting(meeting.id);
    });

    li.appendChild(btn);
    fragment.appendChild(li);
  }

  dom.meetingsList.replaceChildren(fragment);
}

function renderMeetingDetailVoices() {
  const detail = state.selectedMeetingDetail;
  if (!detail || !Array.isArray(detail.voices) || detail.voices.length === 0) {
    dom.detailVoicesSection.hidden = true;
    dom.detailVoicesList.replaceChildren();
    return;
  }

  dom.detailVoicesSection.hidden = false;
  renderVoicesInto(dom.detailVoicesList, detail.voices, {
    scope: "detail",
    meetingId: detail.id,
    emptyMessage: "",
  });
}

function renderMeetingDetail() {
  if (state.selectedMeetingLoading) {
    dom.meetingDetailEmpty.hidden = false;
    dom.meetingDetailEmpty.textContent = "Carregando transcrição...";
    dom.meetingDetailContent.hidden = true;
    return;
  }

  if (state.selectedMeetingError) {
    dom.meetingDetailEmpty.hidden = false;
    dom.meetingDetailEmpty.textContent = state.selectedMeetingError;
    dom.meetingDetailContent.hidden = true;
    return;
  }

  const detail = state.selectedMeetingDetail;
  if (!detail) {
    dom.meetingDetailEmpty.hidden = false;
    dom.meetingDetailEmpty.textContent =
      "Selecione uma reunião à esquerda para visualizar a transcrição completa.";
    dom.meetingDetailContent.hidden = true;
    return;
  }

  dom.meetingDetailEmpty.hidden = true;
  dom.meetingDetailContent.hidden = false;

  dom.detailTitle.textContent = detail.titulo || `Reunião #${detail.id}`;
  const segCount = Array.isArray(detail.segments) ? detail.segments.length : detail.segment_count;
  const metaParts = [
    formatMeetingDate(detail.data),
    segCount === 1 ? "1 fala" : `${segCount} falas`,
  ];
  if (detail.wav_path) {
    metaParts.push(`WAV: ${detail.wav_path}`);
  }
  dom.detailMeta.textContent = metaParts.join(" · ");

  renderMeetingDetailVoices();
  renderSegmentList(
    dom.detailTranscriptList,
    detail.segments || [],
    "Esta reunião não possui falas transcritas.",
  );
}

function renderExportOptions() {
  const previousValue = dom.exportSelect.value;
  const fragment = document.createDocumentFragment();

  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent =
    state.meetings.length > 0 ? "Selecione uma reunião..." : "Nenhuma reunião disponível";
  fragment.appendChild(placeholder);

  for (const meeting of state.meetings) {
    const opt = document.createElement("option");
    opt.value = String(meeting.id);
    opt.textContent = `#${meeting.id} — ${meeting.titulo || "Sem título"} (${formatMeetingDate(
      meeting.data,
    )})`;
    fragment.appendChild(opt);
  }

  dom.exportSelect.replaceChildren(fragment);

  const validIds = new Set(state.meetings.map((m) => String(m.id)));
  if (previousValue && validIds.has(previousValue)) {
    dom.exportSelect.value = previousValue;
  } else if (state.selectedMeetingId && validIds.has(String(state.selectedMeetingId))) {
    dom.exportSelect.value = String(state.selectedMeetingId);
  } else if (state.liveMeetingId && validIds.has(String(state.liveMeetingId))) {
    dom.exportSelect.value = String(state.liveMeetingId);
  } else {
    dom.exportSelect.value = "";
  }

  updateExportButtonsState();
}

function updateExportButtonsState() {
  const hasSelection = Boolean(dom.exportSelect.value);
  dom.btnDownloadTxt.disabled = !hasSelection;
  dom.btnDownloadMd.disabled = !hasSelection;

  for (const btn of dom.previewButtons) {
    const mode = btn.dataset.previewMode;
    btn.classList.toggle("is-active", mode === exportPreviewMode);
    if (mode !== "off") {
      btn.disabled = !hasSelection;
    }
  }

  if (!hasSelection || exportPreviewMode === "off") {
    dom.exportPreviewBox.hidden = true;
    dom.exportPreviewContent.textContent = "";
    dom.exportPreviewStatus.textContent = "";
  }
}

async function refreshExportPreview() {
  const meetingId = dom.exportSelect.value;
  if (!meetingId || exportPreviewMode === "off") {
    updateExportButtonsState();
    return;
  }

  const requestToken = ++exportPreviewToken;
  dom.exportPreviewBox.hidden = false;
  dom.exportPreviewStatus.textContent = `Carregando pré-visualização (.${exportPreviewMode})...`;
  dom.exportPreviewContent.textContent = "";

  try {
    const { text, filename } = await fetchMeetingExport(meetingId, exportPreviewMode);
    if (requestToken !== exportPreviewToken) {
      return;
    }
    dom.exportPreviewStatus.textContent = `Arquivo: ${filename}`;
    dom.exportPreviewContent.textContent = text;
  } catch (error) {
    if (requestToken !== exportPreviewToken) {
      return;
    }
    dom.exportPreviewStatus.textContent = getErrorMessage(
      error,
      "Não foi possível carregar a pré-visualização.",
    );
    dom.exportPreviewContent.textContent = "";
  }
}

async function handleExportDownload(meetingId, format) {
  if (!meetingId) {
    return;
  }
  try {
    const { filename } = await downloadMeetingExport(meetingId, format);
    notify(`Download iniciado: ${filename}`, { level: "success", autoHideMs: 3500 });
  } catch (error) {
    notify(getErrorMessage(error, "Falha ao exportar a transcrição."), {
      level: "error",
      title: "Erro na exportação",
    });
  }
}

async function loadMeetingsList() {
  const requestToken = ++meetingsLoadToken;
  state.meetingsLoading = true;
  state.meetingsError = null;
  renderMeetingsList();

  try {
    const data = await fetchMeetings();
    if (requestToken !== meetingsLoadToken) {
      return;
    }
    state.meetings = Array.isArray(data.meetings) ? data.meetings : [];
    state.meetingsError = null;
  } catch (error) {
    if (requestToken !== meetingsLoadToken) {
      return;
    }
    state.meetingsError = getErrorMessage(error, "Não foi possível listar as reuniões.");
  } finally {
    if (requestToken === meetingsLoadToken) {
      state.meetingsLoading = false;
      renderMeetingsList();
      renderExportOptions();
    }
  }
}

async function selectMeeting(meetingId) {
  const requestToken = ++meetingDetailToken;
  state.selectedMeetingId = Number(meetingId);
  state.selectedMeetingLoading = true;
  state.selectedMeetingError = null;
  renderMeetingsList();
  renderMeetingDetail();

  try {
    const detail = await fetchMeetingDetail(meetingId);
    if (requestToken !== meetingDetailToken) {
      return;
    }
    state.selectedMeetingDetail = detail;
    state.selectedMeetingError = null;
  } catch (error) {
    if (requestToken !== meetingDetailToken) {
      return;
    }
    state.selectedMeetingDetail = null;
    state.selectedMeetingError = getErrorMessage(error, "Não foi possível abrir esta reunião.");
  } finally {
    if (requestToken === meetingDetailToken) {
      state.selectedMeetingLoading = false;
      renderMeetingDetail();
    }
  }
}

async function hydrateLiveMeetingFromApi(meetingId) {
  if (!meetingId || isDismissedMeeting(meetingId)) {
    return;
  }
  try {
    const detail = await fetchMeetingDetail(meetingId);
    if (isDismissedMeeting(meetingId) || isDismissedMeeting(detail?.id)) {
      return;
    }
    if (state.liveMeetingId !== null && Number(state.liveMeetingId) !== Number(meetingId)) {
      return;
    }
    state.liveMeetingId = detail.id;
    state.liveMeetingTitle = detail.titulo || state.liveMeetingTitle;
    state.liveMeetingWavPath = detail.wav_path ?? state.liveMeetingWavPath;
    state.liveSegments = mergeSegments(state.liveSegments, detail.segments || []);

    let voices = [];
    for (const voice of detail.voices || []) {
      voices = upsertVoice(voices, voice);
    }
    state.liveVoices = voices;

    renderControls();
    renderLiveTranscript();
    renderLiveVoices();
  } catch {
    // Non-fatal during reconnect; live WS events will keep arriving.
  }
}

function applyStatusPayload(statusPayload) {
  if (!statusPayload || typeof statusPayload !== "object") {
    return;
  }

  const isStaleDismissedStatus =
    Boolean(statusPayload.active_meeting) &&
    isDismissedMeeting(statusPayload.active_meeting.id) &&
    statusPayload.state !== "recording";

  state.status = {
    ...state.status,
    ...statusPayload,
    ...(isStaleDismissedStatus
      ? {
          elapsed_s: state.status.elapsed_s,
          started_at: state.status.started_at,
          active_meeting: state.status.active_meeting,
          voices: state.status.voices,
        }
      : {}),
  };

  if (!saveWavInitialized && typeof statusPayload.save_wav_default === "boolean") {
    dom.saveWavToggle.checked = statusPayload.save_wav_default;
    saveWavInitialized = true;
  }
  if (!captureMicInitialized && typeof statusPayload.capture_mic_default === "boolean") {
    dom.captureMicToggle.checked = statusPayload.capture_mic_default;
    captureMicInitialized = true;
  }

  if (statusPayload.active_meeting && !isStaleDismissedStatus) {
    const active = statusPayload.active_meeting;
    dismissedLiveMeetingId = null;
    if (state.liveMeetingId !== active.id) {
      state.liveMeetingId = active.id;
      state.liveSegments = [];
      state.liveVoices = [];
      clearLiveVoiceUiState();
    }
    state.liveMeetingTitle = active.titulo || "";
    state.liveMeetingWavPath = active.wav_path || null;
  }

  if (!isStaleDismissedStatus && Array.isArray(statusPayload.voices) && state.status.state !== "idle") {
    let voices = state.liveVoices;
    for (const v of statusPayload.voices) {
      voices = upsertVoice(voices, v);
    }
    state.liveVoices = voices;
  }

  renderHeader();
  renderBanners();
  renderControls();
  renderLiveVoices();
}

async function syncStatusFromApi({ hydrateActive = true } = {}) {
  try {
    const statusData = await fetchStatus();
    applyStatusPayload(statusData);
    if (hydrateActive && statusData.active_meeting?.id) {
      await hydrateLiveMeetingFromApi(statusData.active_meeting.id);
    }
  } catch (error) {
    notify(getErrorMessage(error, "Não foi possível consultar /api/status."), {
      level: "error",
      title: "Falha ao sincronizar status",
    });
  }
}

function handleWebSocketMessage(payload) {
  if (!payload || typeof payload !== "object") {
    return;
  }

  switch (payload.type) {
    case "status":
      handleWsStatusEvent(payload);
      break;
    case "segment":
      handleWsSegmentEvent(payload);
      break;
    case "voice_detected":
      handleWsVoiceDetectedEvent(payload);
      break;
    case "voice_renamed":
      handleWsVoiceRenamedEvent(payload);
      break;
    case "error":
      handleWsErrorEvent(payload);
      break;
    default:
      break;
  }
}

function handleWsStatusEvent(event) {
  const prevState = state.status.state;
  const isStaleDismissedStop =
    event.event === "recording_stopped" && isDismissedMeeting(event.meeting_id);
  const isStaleDismissedSnapshot =
    event.event === "snapshot" &&
    isDismissedMeeting(event.meeting_id) &&
    event.state !== "recording";
  const ignoreDismissedSessionFields = isStaleDismissedStop || isStaleDismissedSnapshot;
  let shouldRenderTranscript = false;
  state.status = {
    ...state.status,
    state: event.state ?? state.status.state,
    device: event.device ?? state.status.device,
    requested_device: event.requested_device ?? state.status.requested_device,
    fell_back_to_cpu:
      event.fell_back_to_cpu !== undefined ? event.fell_back_to_cpu : state.status.fell_back_to_cpu,
    whisper_model: event.whisper_model ?? state.status.whisper_model,
    diarization_status: event.diarization_status ?? state.status.diarization_status,
    started_at:
      !ignoreDismissedSessionFields && event.started_at !== undefined
        ? event.started_at
        : state.status.started_at,
    elapsed_s:
      !ignoreDismissedSessionFields && event.elapsed_s !== undefined
        ? event.elapsed_s
        : state.status.elapsed_s,
    capture_mic: event.capture_mic !== undefined ? event.capture_mic : state.status.capture_mic,
    mic_status: event.mic_status !== undefined ? event.mic_status : state.status.mic_status,
    sink: event.sink !== undefined ? event.sink : state.status.sink,
    source: event.source !== undefined ? event.source : state.status.source,
  };

  if (event.event === "recording_started" && event.meeting_id) {
    dismissedLiveMeetingId = null;
    if (Number(state.liveMeetingId) !== Number(event.meeting_id)) {
      state.liveMeetingId = event.meeting_id;
      state.liveSegments = [];
      state.liveVoices = [];
      clearLiveVoiceUiState();
      autoScrollEnabled = true;
      hasUnseenSegments = false;
      shouldRenderTranscript = true;
    }
    state.liveMeetingTitle = event.meeting_title || "";
    state.liveMeetingWavPath = event.wav_path || null;
  } else if (event.event === "snapshot" && event.meeting_id) {
    if (!isStaleDismissedSnapshot) {
      dismissedLiveMeetingId = null;
      const changedMeeting = Number(state.liveMeetingId) !== Number(event.meeting_id);
      state.liveMeetingId = event.meeting_id;
      state.liveMeetingTitle = event.meeting_title || state.liveMeetingTitle;
      state.liveMeetingWavPath = event.wav_path ?? state.liveMeetingWavPath;
      if (changedMeeting) {
        state.liveSegments = [];
        state.liveVoices = [];
        clearLiveVoiceUiState();
        shouldRenderTranscript = true;
      }
      void hydrateLiveMeetingFromApi(event.meeting_id);
    }
  } else if (event.event === "recording_stopped") {
    if (
      event.wav_path &&
      state.liveMeetingId !== null &&
      (!event.meeting_id || Number(event.meeting_id) === Number(state.liveMeetingId))
    ) {
      state.liveMeetingWavPath = event.wav_path;
    }
    if (prevState !== "idle" && !newTranscriptionPending) {
      void loadMeetingsList();
    }
  } else if (event.event === "sink_changed") {
    const prevName = event.previous_sink?.description || event.previous_sink?.node_name;
    const nextName = event.sink?.description || event.sink?.node_name || "novo dispositivo";
    const desc = prevName
      ? `Dispositivo de áudio alterado: ${prevName} → ${nextName}.`
      : `Dispositivo de áudio alterado para ${nextName}.`;
    notify(desc, { level: "info", title: "Troca de dispositivo de áudio", autoHideMs: 8000 });
  } else if (event.event === "source_changed") {
    const prevName = event.previous_source?.description || event.previous_source?.node_name;
    const nextName = event.source?.description || event.source?.node_name || "novo microfone";
    const desc = prevName
      ? `Microfone alterado: ${prevName} → ${nextName}.`
      : `Microfone alterado para ${nextName}.`;
    notify(desc, { level: "info", title: "Troca de microfone", autoHideMs: 8000 });
  } else if (event.event === "source_unavailable") {
    state.status.mic_status = "unavailable";
    state.status.source = null;
  }

  if (state.liveSegments.length === 0 && prevState !== state.status.state) {
    shouldRenderTranscript = true;
  }

  if (!ignoreDismissedSessionFields && Array.isArray(event.voices) && state.liveMeetingId !== null) {
    let voices = state.liveVoices;
    for (const v of event.voices) {
      voices = upsertVoice(voices, v);
    }
    state.liveVoices = voices;
  }

  renderHeader();
  renderBanners();
  renderControls();
  if (shouldRenderTranscript) {
    renderLiveTranscript();
  }
  renderLiveVoices();
}

function handleWsSegmentEvent(event) {
  if (isDismissedMeeting(event.meeting_id)) {
    return;
  }

  if (state.liveMeetingId === null && event.meeting_id) {
    state.liveMeetingId = event.meeting_id;
  }

  if (
    state.liveMeetingId !== null &&
    event.meeting_id &&
    Number(event.meeting_id) !== Number(state.liveMeetingId)
  ) {
    return;
  }

  state.liveSegments = mergeSegments(state.liveSegments, [event]);

  if (event.voice_id) {
    state.liveVoices = upsertVoice(state.liveVoices, {
      voice_id: event.voice_id,
      speaker_name: event.speaker_name,
      is_enrolled: Boolean(event.is_enrolled),
    });
  }

  renderLiveTranscript({ newSegmentArrived: true });
  renderLiveVoices();
}

function handleWsVoiceDetectedEvent(event) {
  if (!event.voice_id || isDismissedMeeting(event.meeting_id)) {
    return;
  }
  if (
    state.liveMeetingId !== null &&
    event.meeting_id &&
    Number(event.meeting_id) !== Number(state.liveMeetingId)
  ) {
    return;
  }
  if (state.liveMeetingId === null && event.meeting_id) {
    state.liveMeetingId = event.meeting_id;
  }

  state.liveVoices = upsertVoice(state.liveVoices, {
    voice_id: event.voice_id,
    speaker_name: event.speaker_name,
    sample_count: event.sample_count,
    is_enrolled: Boolean(event.is_enrolled),
  });

  renderLiveVoices();
}

function handleWsVoiceRenamedEvent(event) {
  const newName = event.new_name || event.speaker_name;
  if (!event.voice_id || !newName) {
    return;
  }

  const isMerged = Boolean(event.merged && event.merged_from_voice_id);
  const targetVoiceId = (isMerged ? event.merged_into_voice_id : null) || event.voice_id;

  clearVoiceUiState(event.meeting_id, [
    event.voice_id,
    event.merged_from_voice_id,
    event.merged_into_voice_id,
  ]);

  state = applyVoiceRename(state, {
    meetingId: event.meeting_id,
    voiceId: targetVoiceId,
    newName,
    mergedFromVoiceId: isMerged ? event.merged_from_voice_id : null,
    mergedIntoVoiceId: isMerged ? targetVoiceId : null,
    targetVoice: isMerged ? event.target_voice || null : null,
  });

  renderLiveTranscript();
  renderLiveVoices();
  renderMeetingDetail();
}

function handleWsErrorEvent(event) {
  const isRecoverable = event.recoverable === true;
  if (event.state) {
    state.status.state = event.state;
  }
  if (event.message && (!isRecoverable || state.status.state !== "recording")) {
    state.status.last_error = event.message;
  }
  const text = event.hint ? `${event.message} — ${event.hint}` : event.message || "Erro interno.";
  const title = isRecoverable
    ? event.code === "diarization_degraded"
      ? "Diarização degradada"
      : event.code === "mic_unavailable"
        ? "Microfone indisponível"
        : event.code === "mic_capture_error"
          ? "Captura de microfone interrompida"
          : event.code
            ? `Aviso (${event.code})`
            : "Aviso do servidor"
    : event.code
      ? `Erro (${event.code})`
      : "Erro do servidor";

  notify(text, {
    level: isRecoverable ? "warning" : "error",
    title,
    autoHideMs: isRecoverable ? 8000 : 0,
  });
  renderHeader();
  renderBanners();
  renderControls();
}

function switchTab(tabName) {
  if (!dom.panels[tabName]) {
    return;
  }
  state.activeTab = tabName;

  for (const btn of dom.tabs) {
    const isActive = btn.dataset.tab === tabName;
    btn.classList.toggle("is-active", isActive);
    btn.setAttribute("aria-selected", String(isActive));
    btn.tabIndex = isActive ? 0 : -1;
  }

  for (const [name, panel] of Object.entries(dom.panels)) {
    panel.hidden = name !== tabName;
  }

  if (tabName === "meetings" || tabName === "export") {
    void loadMeetingsList();
  }
}

async function handleStartRecording() {
  if (recordingActionPending || state.status.state === "recording") {
    return;
  }

  recordingActionPending = true;
  renderControls();

  try {
    const result = await startRecording({
      titulo: dom.titleInput.value,
      saveWav: dom.saveWavToggle.checked,
      captureMic: dom.captureMicToggle.checked,
    });

    const nextMeetingId = result.meeting?.id ?? null;
    const isSameMeeting =
      nextMeetingId !== null &&
      state.liveMeetingId !== null &&
      Number(state.liveMeetingId) === Number(nextMeetingId);

    dismissedLiveMeetingId = null;
    state.liveMeetingId = nextMeetingId;
    state.liveMeetingTitle = result.meeting?.titulo || dom.titleInput.value.trim();
    state.liveMeetingWavPath = result.meeting?.wav_path || null;
    if (!isSameMeeting) {
      state.liveSegments = [];
      state.liveVoices = [];
      clearLiveVoiceUiState();
      autoScrollEnabled = true;
      hasUnseenSegments = false;
    }

    applyStatusPayload(result.status);
    renderLiveTranscript();
    renderLiveVoices();
    dom.titleInput.value = "";
  } catch (error) {
    notify(getErrorMessage(error, "Não foi possível iniciar a gravação."), {
      level: "error",
      title: "Falha ao iniciar gravação",
      autoHideMs: 0,
    });
    await syncStatusFromApi({ hydrateActive: false });
  } finally {
    recordingActionPending = false;
    renderControls();
  }
}

async function handleStopRecording() {
  if (recordingActionPending || state.status.state !== "recording") {
    return;
  }

  recordingActionPending = true;
  state.status.state = "stopping";
  renderHeader();
  renderControls();

  try {
    const result = await stopRecording();
    if (result.meeting?.id) {
      state.liveMeetingId = result.meeting.id;
      state.liveMeetingTitle = result.meeting.titulo || state.liveMeetingTitle;
      state.liveMeetingWavPath = result.meeting.wav_path ?? state.liveMeetingWavPath;
    }
    applyStatusPayload(result.status);
    if (state.liveMeetingId !== null) {
      await hydrateLiveMeetingFromApi(state.liveMeetingId);
    }
    await loadMeetingsList();
  } catch (error) {
    notify(getErrorMessage(error, "Não foi possível parar a gravação."), {
      level: "error",
      title: "Falha ao parar gravação",
      autoHideMs: 0,
    });
    await syncStatusFromApi({ hydrateActive: true });
  } finally {
    recordingActionPending = false;
    renderControls();
  }
}

async function handleNewTranscription() {
  if (!canStartNewTranscription(state, { recordingActionPending })) {
    return;
  }

  const wasRecording = state.status.state === "recording";
  const previousMeetingId = state.liveMeetingId;
  const previousMeetingTitle = state.liveMeetingTitle;
  let savedMeeting = null;
  let shouldFocusTitle = false;

  recordingActionPending = true;
  newTranscriptionPending = true;
  if (wasRecording) {
    state.status.state = "stopping";
    renderHeader();
  }
  renderControls();

  try {
    if (wasRecording) {
      const result = await stopRecording();
      savedMeeting = result.meeting ?? null;
      if (result.meeting?.id) {
        state.liveMeetingId = result.meeting.id;
        state.liveMeetingTitle = result.meeting.titulo || state.liveMeetingTitle;
        state.liveMeetingWavPath = result.meeting.wav_path ?? state.liveMeetingWavPath;
      }
      applyStatusPayload(result.status);

      if (result.status?.state === "error") {
        await loadMeetingsList();
        notify(
          result.status.last_error ||
            "A gravação foi encerrada com erro. A transcrição atual foi mantida na tela para conferência.",
          {
            level: "error",
            title: "Erro ao finalizar gravação",
            autoHideMs: 0,
          },
        );
        return;
      }
    }

    await loadMeetingsList();

    dismissedLiveMeetingId = savedMeeting?.id ?? state.liveMeetingId ?? previousMeetingId ?? null;
    state = resetLiveSession(state);
    clearLiveVoiceUiState();
    autoScrollEnabled = true;
    hasUnseenSegments = false;
    dom.titleInput.value = "";

    renderHeader();
    renderBanners();
    renderControls();
    renderLiveTranscript();
    renderLiveVoices();

    shouldFocusTitle = true;

    const savedTitle = savedMeeting?.titulo || previousMeetingTitle;
    const savedLabel = savedTitle
      ? `"${savedTitle}"`
      : dismissedLiveMeetingId !== null
        ? `Reunião #${dismissedLiveMeetingId}`
        : "A transcrição anterior";

    if (state.meetingsError) {
      notify(
        `${savedLabel} foi encerrada e o painel está pronto para uma nova transcrição, mas não foi possível atualizar a lista de reuniões agora.`,
        {
          level: "warning",
          title: "Nova transcrição pronta",
          autoHideMs: 8000,
        },
      );
    } else {
      notify(
        `${savedLabel} foi salva no histórico. Nova transcrição pronta para gravar.`,
        {
          level: "success",
          title: "Nova transcrição pronta",
          autoHideMs: 5000,
        },
      );
    }
  } catch (error) {
    notify(
      getErrorMessage(
        error,
        "Não foi possível salvar a transcrição atual para iniciar uma nova.",
      ),
      {
        level: "error",
        title: "Falha ao iniciar nova transcrição",
        autoHideMs: 0,
      },
    );
    await syncStatusFromApi({ hydrateActive: true });
  } finally {
    recordingActionPending = false;
    newTranscriptionPending = false;
    renderControls();
    if (shouldFocusTitle && !dom.titleInput.disabled) {
      dom.titleInput.focus();
    }
  }
}

function bindEvents() {
  // Tabs click & keyboard navigation
  dom.tabs.forEach((btn, idx) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    btn.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") {
        return;
      }
      event.preventDefault();
      const delta = event.key === "ArrowRight" ? 1 : -1;
      const nextIdx = (idx + delta + dom.tabs.length) % dom.tabs.length;
      dom.tabs[nextIdx].focus();
      switchTab(dom.tabs[nextIdx].dataset.tab);
    });
  });

  // Recording controls
  dom.btnRecord.addEventListener("click", () => {
    void handleStartRecording();
  });
  dom.btnStop.addEventListener("click", () => {
    void handleStopRecording();
  });
  dom.btnNewTranscription.addEventListener("click", () => {
    void handleNewTranscription();
  });

  // Smart auto-scroll tracking
  dom.liveTranscriptList.addEventListener("scroll", () => {
    const el = dom.liveTranscriptList;
    const atBottom = shouldAutoScroll(el.scrollHeight, el.scrollTop, el.clientHeight);
    autoScrollEnabled = atBottom;
    if (atBottom) {
      hasUnseenSegments = false;
    }
    updateScrollButton();
  });

  dom.btnScrollBottom.addEventListener("click", () => {
    autoScrollEnabled = true;
    hasUnseenSegments = false;
    dom.liveTranscriptList.scrollTop = dom.liveTranscriptList.scrollHeight;
    updateScrollButton();
  });

  // Meetings tab actions
  dom.btnRefreshMeetings.addEventListener("click", () => {
    void loadMeetingsList();
  });
  dom.btnDetailExportTxt.addEventListener("click", () => {
    if (state.selectedMeetingDetail) {
      void handleExportDownload(state.selectedMeetingDetail.id, "txt");
    }
  });
  dom.btnDetailExportMd.addEventListener("click", () => {
    if (state.selectedMeetingDetail) {
      void handleExportDownload(state.selectedMeetingDetail.id, "md");
    }
  });

  // Export tab actions
  dom.btnRefreshExport.addEventListener("click", () => {
    void loadMeetingsList();
  });
  dom.exportSelect.addEventListener("change", () => {
    updateExportButtonsState();
    if (exportPreviewMode !== "off") {
      void refreshExportPreview();
    }
  });
  dom.btnDownloadTxt.addEventListener("click", () => {
    void handleExportDownload(dom.exportSelect.value, "txt");
  });
  dom.btnDownloadMd.addEventListener("click", () => {
    void handleExportDownload(dom.exportSelect.value, "md");
  });

  for (const btn of dom.previewButtons) {
    btn.addEventListener("click", () => {
      exportPreviewMode = btn.dataset.previewMode || "off";
      updateExportButtonsState();
      if (exportPreviewMode !== "off") {
        void refreshExportPreview();
      }
    });
  }
}

function initWebSocket() {
  const wsClient = new ResilientWebSocketClient({
    onConnect: ({ isReconnect }) => {
      state.wsState = "connected";
      reconnectAttempt = 0;
      renderHeader();
      renderBanners();
      if (isReconnect) {
        notify("Conexão ao vivo restabelecida.", { level: "success", autoHideMs: 3500 });
        void syncStatusFromApi({ hydrateActive: true });
      }
    },
    onReconnecting: ({ attempt }) => {
      state.wsState = "reconnecting";
      reconnectAttempt = attempt;
      renderHeader();
      renderBanners();
    },
    onDisconnect: () => {
      state.wsState = "disconnected";
      renderHeader();
      renderBanners();
    },
    onMessage: handleWebSocketMessage,
  });

  wsClient.connect();
  window.addEventListener("beforeunload", () => {
    wsClient.disconnect();
  });
}

async function boot() {
  bindEvents();
  renderHeader();
  renderBanners();
  renderControls();
  renderLiveTranscript();
  renderLiveVoices();
  updateExportButtonsState();

  await syncStatusFromApi({ hydrateActive: true });
  void loadMeetingsList();
  initWebSocket();
}

void boot();
