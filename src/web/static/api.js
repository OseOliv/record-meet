import { extractFilenameFromContentDisposition } from "./state.js";

export class ApiError extends Error {
  constructor(message, status, detail = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function parseErrorMessage(response) {
  const fallback = `Erro na requisição (HTTP ${response.status}).`;
  const contentType = response.headers.get("content-type") || "";

  if (contentType.includes("application/json")) {
    try {
      const data = await response.json();
      if (typeof data?.detail === "string" && data.detail.trim()) {
        return { message: data.detail.trim(), detail: data.detail };
      }
      if (Array.isArray(data?.detail) && data.detail.length > 0) {
        const first = data.detail[0];
        const msg = first?.msg || fallback;
        return { message: String(msg), detail: data.detail };
      }
    } catch {
      return { message: fallback, detail: null };
    }
  }

  try {
    const text = (await response.text()).trim();
    if (text) {
      return { message: text, detail: text };
    }
  } catch {
    // Ignore body read error and fall back to status text.
  }

  return { message: fallback, detail: null };
}

async function requestJson(url, options = {}) {
  const headers = {
    Accept: "application/json",
    ...(options.headers || {}),
  };

  let response;
  try {
    response = await fetch(url, { ...options, headers });
  } catch {
    throw new ApiError("Não foi possível conectar ao servidor local.", 0);
  }

  if (!response.ok) {
    const parsed = await parseErrorMessage(response);
    throw new ApiError(parsed.message, response.status, parsed.detail);
  }

  return response.json();
}

export function fetchStatus() {
  return requestJson("/api/status");
}

export function startRecording({ titulo = "", saveWav, captureMic } = {}) {
  const body = {};
  const trimmedTitle = typeof titulo === "string" ? titulo.trim() : "";
  if (trimmedTitle) {
    body.titulo = trimmedTitle;
  }
  if (typeof saveWav === "boolean") {
    body.save_wav = saveWav;
  }
  if (typeof captureMic === "boolean") {
    body.capture_mic = captureMic;
  }

  return requestJson("/api/recordings/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export function stopRecording() {
  return requestJson("/api/recordings/stop", {
    method: "POST",
  });
}

export function enrollVoice(meetingId, voiceId, name) {
  const encodedMeetingId = encodeURIComponent(String(meetingId));
  const encodedVoiceId = encodeURIComponent(String(voiceId));
  return requestJson(`/api/meetings/${encodedMeetingId}/voices/${encodedVoiceId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: String(name).trim() }),
  });
}

export function fetchMeetings({ limit = null, offset = 0 } = {}) {
  const params = new URLSearchParams();
  if (limit !== null && limit !== undefined) {
    params.set("limit", String(limit));
  }
  if (offset) {
    params.set("offset", String(offset));
  }
  const query = params.toString();
  return requestJson(query ? `/api/meetings?${query}` : "/api/meetings");
}

export function fetchMeetingDetail(meetingId) {
  const encodedMeetingId = encodeURIComponent(String(meetingId));
  return requestJson(`/api/meetings/${encodedMeetingId}`);
}

export async function fetchMeetingExport(meetingId, format = "txt") {
  const encodedMeetingId = encodeURIComponent(String(meetingId));
  const encodedFormat = encodeURIComponent(String(format));
  const url = `/api/meetings/${encodedMeetingId}/export?format=${encodedFormat}`;

  let response;
  try {
    response = await fetch(url);
  } catch {
    throw new ApiError("Não foi possível conectar ao servidor local.", 0);
  }

  if (!response.ok) {
    const parsed = await parseErrorMessage(response);
    throw new ApiError(parsed.message, response.status, parsed.detail);
  }

  const contentType = response.headers.get("content-type") || "text/plain; charset=utf-8";
  const disposition = response.headers.get("content-disposition") || "";
  const fallbackName = `reuniao-${meetingId}.${format}`;
  const filename = extractFilenameFromContentDisposition(disposition, fallbackName);
  const text = await response.text();

  return { text, filename, contentType };
}

export async function downloadMeetingExport(meetingId, format = "txt") {
  const { text, filename, contentType } = await fetchMeetingExport(meetingId, format);
  const blob = new Blob([text], { type: contentType });
  const objectUrl = URL.createObjectURL(blob);

  try {
    const link = document.createElement("a");
    link.href = objectUrl;
    link.download = filename;
    link.rel = "noopener";
    document.body.appendChild(link);
    link.click();
    link.remove();
  } finally {
    setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
  }

  return { filename };
}
