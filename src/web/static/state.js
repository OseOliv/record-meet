/**
 * Pure state helpers and formatting utilities for the Record Meet web UI.
 * Kept DOM-free so every function can be tested directly under `node --test`.
 */

export function createInitialState() {
  return {
    activeTab: "live",
    status: {
      state: "idle",
      device: "cpu",
      requested_device: "auto",
      fell_back_to_cpu: false,
      whisper_model: "",
      whisper_compute_type: "",
      diarization_status: "idle",
      database_available: true,
      hf_token_configured: null,
      save_wav_default: false,
      capture_mic_default: false,
      capture_mic: false,
      mic_status: "disabled",
      active_meeting: null,
      started_at: null,
      elapsed_s: 0,
      sink: null,
      source: null,
      voices: [],
      last_error: null,
    },
    wsState: "disconnected",
    liveMeetingId: null,
    liveMeetingTitle: "",
    liveMeetingWavPath: null,
    liveSegments: [],
    liveVoices: [],
    meetings: [],
    meetingsLoading: false,
    meetingsError: null,
    selectedMeetingId: null,
    selectedMeetingDetail: null,
    selectedMeetingLoading: false,
    selectedMeetingError: null,
  };
}

export function formatElapsed(seconds) {
  const numeric = Number(seconds);
  if (!Number.isFinite(numeric) || numeric <= 0) {
    return "00:00";
  }

  const totalSeconds = Math.floor(numeric);
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const secs = totalSeconds % 60;

  const pad = (value) => String(value).padStart(2, "0");
  if (hours > 0) {
    return `${pad(hours)}:${pad(minutes)}:${pad(secs)}`;
  }
  return `${pad(minutes)}:${pad(secs)}`;
}

export function formatDeviceMode(device, options = undefined) {
  const normalized = typeof device === "string" ? device.trim().toLowerCase() : "";
  const baseLabel = normalized === "cuda" ? "GPU" : "CPU";

  if (!options) {
    return baseLabel;
  }

  const parts = [baseLabel];
  if (options.whisperModel) {
    parts.push(String(options.whisperModel));
  }
  if (options.fellBackToCpu && baseLabel === "CPU") {
    parts.push("fallback CPU");
  }
  return parts.join(" · ");
}

export function formatMeetingDate(isoString) {
  if (!isoString || typeof isoString !== "string") {
    return "Data indisponível";
  }

  const parsed = new Date(isoString);
  if (Number.isNaN(parsed.getTime())) {
    return isoString;
  }

  try {
    return new Intl.DateTimeFormat("pt-BR", {
      day: "2-digit",
      month: "2-digit",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    }).format(parsed);
  } catch {
    return parsed.toISOString();
  }
}

export function formatSegmentLine(segment) {
  if (!segment || typeof segment !== "object") {
    return "[00:00] Desconhecido: ";
  }

  const timestamp =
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

  return `[${timestamp}] ${speaker}: ${text}`;
}

function segmentSortComparator(a, b) {
  const tIniA = Number.isFinite(Number(a.t_ini)) ? Number(a.t_ini) : 0;
  const tIniB = Number.isFinite(Number(b.t_ini)) ? Number(b.t_ini) : 0;
  if (tIniA !== tIniB) {
    return tIniA - tIniB;
  }

  const idA = Number.isFinite(Number(a.id)) ? Number(a.id) : Number.MAX_SAFE_INTEGER;
  const idB = Number.isFinite(Number(b.id)) ? Number(b.id) : Number.MAX_SAFE_INTEGER;
  if (idA !== idB) {
    return idA - idB;
  }

  const seqA = Number.isFinite(Number(a.sequence)) ? Number(a.sequence) : 0;
  const seqB = Number.isFinite(Number(b.sequence)) ? Number(b.sequence) : 0;
  return seqA - seqB;
}

function segmentDedupeKey(segment) {
  if (segment && segment.id !== null && segment.id !== undefined && segment.id !== "") {
    return `id:${segment.id}`;
  }
  const seq = segment?.sequence ?? "";
  const tIni = segment?.t_ini ?? "";
  const text = segment?.texto ?? segment?.text ?? "";
  return `fallback:${seq}:${tIni}:${text}`;
}

export function mergeSegments(existing, incoming) {
  const currentList = Array.isArray(existing) ? existing : [];
  const incomingList = Array.isArray(incoming) ? incoming : incoming ? [incoming] : [];

  const byKey = new Map();
  for (const seg of currentList) {
    if (seg && typeof seg === "object") {
      byKey.set(segmentDedupeKey(seg), seg);
    }
  }
  for (const seg of incomingList) {
    if (seg && typeof seg === "object") {
      const key = segmentDedupeKey(seg);
      const prev = byKey.get(key);
      byKey.set(key, prev ? { ...prev, ...seg } : { ...seg });
    }
  }

  return Array.from(byKey.values()).sort(segmentSortComparator);
}

function voiceOrderValue(voiceId) {
  const match = /(\d+)\s*$/.exec(String(voiceId));
  return match ? Number(match[1]) : null;
}

function compareVoices(a, b) {
  const numA = voiceOrderValue(a.voice_id);
  const numB = voiceOrderValue(b.voice_id);
  if (numA !== null && numB !== null && numA !== numB) {
    return numA - numB;
  }
  return String(a.voice_id).localeCompare(String(b.voice_id), "pt-BR", { numeric: true });
}

export function upsertVoice(voices, voicePayload) {
  const list = Array.isArray(voices) ? voices.map((v) => ({ ...v })) : [];
  if (!voicePayload || typeof voicePayload !== "object") {
    return list;
  }

  const rawVoiceId = voicePayload.voice_id;
  if (rawVoiceId === null || rawVoiceId === undefined) {
    return list;
  }

  const voiceId = String(rawVoiceId).trim();
  if (!voiceId) {
    return list;
  }

  const idx = list.findIndex((item) => item.voice_id === voiceId);
  const previous = idx >= 0 ? list[idx] : {};

  const displayName =
    typeof voicePayload.display_name === "string" && voicePayload.display_name.trim()
      ? voicePayload.display_name.trim()
      : typeof previous.display_name === "string" && previous.display_name.trim()
        ? previous.display_name.trim()
        : null;

  const isEnrolled = Boolean(
    voicePayload.is_enrolled ?? previous.is_enrolled ?? Boolean(displayName),
  );

  const speakerName =
    (typeof voicePayload.speaker_name === "string" && voicePayload.speaker_name.trim()) ||
    displayName ||
    (typeof previous.speaker_name === "string" && previous.speaker_name.trim()) ||
    voiceId;

  const normalized = {
    ...previous,
    ...voicePayload,
    voice_id: voiceId,
    display_name: displayName,
    speaker_name: speakerName,
    is_enrolled: isEnrolled,
    sample_count: Number(voicePayload.sample_count ?? previous.sample_count ?? 0),
    total_speech_s: Number(voicePayload.total_speech_s ?? previous.total_speech_s ?? 0),
    isNew: !isEnrolled,
    needsIdentification: !isEnrolled,
  };

  if (idx >= 0) {
    list[idx] = normalized;
  } else {
    list.push(normalized);
  }

  list.sort(compareVoices);
  return list;
}

function renameVoicesArray(
  voices,
  voiceId,
  trimmedName,
  { mergedFromVoiceId = null, targetVoice = null } = {},
) {
  if (!Array.isArray(voices)) {
    return [];
  }

  const isMerge = Boolean(mergedFromVoiceId && mergedFromVoiceId !== voiceId);
  if (isMerge) {
    const sourceEntry = voices.find((v) => v.voice_id === mergedFromVoiceId) || null;
    const targetEntry = voices.find((v) => v.voice_id === voiceId) || null;
    const filtered = voices.filter((v) => v.voice_id !== mergedFromVoiceId);

    const serverCount =
      targetVoice && Number.isFinite(Number(targetVoice.sample_count))
        ? Number(targetVoice.sample_count)
        : null;
    const serverSpeech =
      targetVoice && Number.isFinite(Number(targetVoice.total_speech_s))
        ? Number(targetVoice.total_speech_s)
        : null;

    const sampleCount =
      serverCount !== null
        ? serverCount
        : Number(targetEntry?.sample_count ?? 0) + Number(sourceEntry?.sample_count ?? 0);
    const totalSpeechS =
      serverSpeech !== null
        ? serverSpeech
        : Number(targetEntry?.total_speech_s ?? 0) + Number(sourceEntry?.total_speech_s ?? 0);

    return upsertVoice(filtered, {
      ...(targetVoice && typeof targetVoice === "object" ? targetVoice : {}),
      voice_id: voiceId,
      display_name: trimmedName,
      speaker_name: trimmedName,
      is_enrolled: true,
      sample_count: sampleCount,
      total_speech_s: totalSpeechS,
    });
  }

  const hasVoice = voices.some((v) => v.voice_id === voiceId);
  const base = hasVoice
    ? voices
    : upsertVoice(voices, {
        voice_id: voiceId,
        display_name: trimmedName,
        speaker_name: trimmedName,
        is_enrolled: true,
      });

  return base
    .map((voice) => {
      if (voice.voice_id !== voiceId) {
        return voice;
      }
      return {
        ...voice,
        display_name: trimmedName,
        speaker_name: trimmedName,
        is_enrolled: true,
        isNew: false,
        needsIdentification: false,
      };
    })
    .sort(compareVoices);
}

function renameSegmentsArray(
  segments,
  voiceId,
  trimmedName,
  { mergedFromVoiceId = null } = {},
) {
  if (!Array.isArray(segments)) {
    return [];
  }
  const hasMergeSource = Boolean(mergedFromVoiceId && mergedFromVoiceId !== voiceId);
  return segments.map((segment) => {
    if (!segment) {
      return segment;
    }
    const matchesTarget = segment.voice_id === voiceId;
    const matchesSource = hasMergeSource && segment.voice_id === mergedFromVoiceId;
    if (!matchesTarget && !matchesSource) {
      return segment;
    }
    return {
      ...segment,
      voice_id: voiceId,
      speaker_name: trimmedName,
      t_falante: trimmedName,
      is_enrolled: true,
    };
  });
}

export function applyVoiceRename(
  state,
  {
    meetingId,
    voiceId,
    newName,
    mergedFromVoiceId = null,
    mergedIntoVoiceId = null,
    targetVoice = null,
  },
) {
  if (!state || typeof state !== "object") {
    return state;
  }
  const rawTargetId =
    typeof mergedIntoVoiceId === "string" && mergedIntoVoiceId.trim()
      ? mergedIntoVoiceId.trim()
      : typeof voiceId === "string"
        ? voiceId.trim()
        : "";
  const trimmedName = typeof newName === "string" ? newName.trim() : "";
  if (!rawTargetId || !trimmedName) {
    return state;
  }

  const normalizedFromId =
    typeof mergedFromVoiceId === "string" &&
    mergedFromVoiceId.trim() &&
    mergedFromVoiceId.trim() !== rawTargetId
      ? mergedFromVoiceId.trim()
      : null;

  const mergeOptions = {
    mergedFromVoiceId: normalizedFromId,
    targetVoice: targetVoice && typeof targetVoice === "object" ? targetVoice : null,
  };

  const nextState = { ...state };
  const hasMeetingId = meetingId !== undefined && meetingId !== null;
  const hasLiveMeetingId = state.liveMeetingId !== null && state.liveMeetingId !== undefined;
  const matchesLive = hasMeetingId
    ? hasLiveMeetingId && Number(state.liveMeetingId) === Number(meetingId)
    : true;

  if (matchesLive) {
    nextState.liveVoices = renameVoicesArray(
      state.liveVoices,
      rawTargetId,
      trimmedName,
      mergeOptions,
    );
    nextState.liveSegments = renameSegmentsArray(
      state.liveSegments,
      rawTargetId,
      trimmedName,
      mergeOptions,
    );
    if (state.status && typeof state.status === "object" && Array.isArray(state.status.voices)) {
      nextState.status = {
        ...state.status,
        voices: renameVoicesArray(state.status.voices, rawTargetId, trimmedName, mergeOptions),
      };
    }
  }

  if (
    state.selectedMeetingDetail &&
    (meetingId === undefined ||
      meetingId === null ||
      Number(state.selectedMeetingDetail.id) === Number(meetingId))
  ) {
    nextState.selectedMeetingDetail = {
      ...state.selectedMeetingDetail,
      voices: renameVoicesArray(
        state.selectedMeetingDetail.voices,
        rawTargetId,
        trimmedName,
        mergeOptions,
      ),
      segments: renameSegmentsArray(
        state.selectedMeetingDetail.segments,
        rawTargetId,
        trimmedName,
        mergeOptions,
      ),
    };
  }

  if (Array.isArray(state.meetings) && meetingId !== undefined && meetingId !== null) {
    nextState.meetings = state.meetings.map((meeting) => {
      if (Number(meeting.id) !== Number(meetingId)) {
        return meeting;
      }
      return {
        ...meeting,
        voices: renameVoicesArray(meeting.voices, rawTargetId, trimmedName, mergeOptions),
      };
    });
  }

  return nextState;
}

export function resetLiveSession(state) {
  if (!state || typeof state !== "object") {
    return state;
  }

  const currentStatus =
    state.status && typeof state.status === "object" ? state.status : {};

  return {
    ...state,
    status: {
      ...currentStatus,
      elapsed_s: 0,
      started_at: null,
      active_meeting: null,
      voices: [],
    },
    liveMeetingId: null,
    liveMeetingTitle: "",
    liveMeetingWavPath: null,
    liveSegments: [],
    liveVoices: [],
  };
}

export function canStartNewTranscription(state, { recordingActionPending = false } = {}) {
  if (!state || typeof state !== "object") {
    return false;
  }
  if (recordingActionPending === true) {
    return false;
  }

  const status = state.status;
  if (status?.database_available === false) {
    return false;
  }
  if (status?.state === "stopping") {
    return false;
  }
  if (status?.state === "recording") {
    return true;
  }

  const hasLiveMeeting = state.liveMeetingId !== null && state.liveMeetingId !== undefined;
  const hasLiveSegments = Array.isArray(state.liveSegments) && state.liveSegments.length > 0;
  const hasLiveVoices = Array.isArray(state.liveVoices) && state.liveVoices.length > 0;
  return hasLiveMeeting || hasLiveSegments || hasLiveVoices;
}

export function shouldAutoScroll(scrollHeight, scrollTop, clientHeight, threshold = 48) {
  const height = Number(scrollHeight);
  const top = Number(scrollTop);
  const client = Number(clientHeight);
  const limit = Number(threshold);

  if (!Number.isFinite(height) || !Number.isFinite(top) || !Number.isFinite(client)) {
    return true;
  }
  const distanceFromBottom = height - (top + client);
  return distanceFromBottom <= (Number.isFinite(limit) ? limit : 48);
}

export function nextReconnectDelayMs(attempt, baseMs = 1000, maxMs = 15000) {
  const safeAttempt = Math.max(0, Math.floor(Number(attempt) || 0));
  const safeBase = Math.max(100, Number(baseMs) || 1000);
  const safeMax = Math.max(safeBase, Number(maxMs) || 15000);
  return Math.min(safeMax, safeBase * 2 ** safeAttempt);
}

export function extractFilenameFromContentDisposition(headerValue, fallbackFilename) {
  const fallback = fallbackFilename || "transcricao.txt";
  if (!headerValue || typeof headerValue !== "string") {
    return fallback;
  }

  const sanitize = (raw) => {
    const cleaned = String(raw)
      .trim()
      .replace(/^["']|["']$/g, "")
      .replace(/[/\\]/g, "_");
    return cleaned || fallback;
  };

  const starMatch = /filename\*\s*=\s*(?:UTF-8''|utf-8'')([^;\r\n]+)/i.exec(headerValue);
  if (starMatch && starMatch[1]) {
    try {
      return sanitize(decodeURIComponent(starMatch[1].trim()));
    } catch {
      return sanitize(starMatch[1]);
    }
  }

  const quotedMatch = /filename\s*=\s*"([^"]+)"/i.exec(headerValue);
  if (quotedMatch && quotedMatch[1]) {
    return sanitize(quotedMatch[1]);
  }

  const plainMatch = /filename\s*=\s*([^;\r\n]+)/i.exec(headerValue);
  if (plainMatch && plainMatch[1]) {
    return sanitize(plainMatch[1]);
  }

  return fallback;
}
