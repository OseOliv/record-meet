import assert from "node:assert/strict";
import test from "node:test";

import {
  applyVoiceRename,
  canStartNewTranscription,
  createInitialState,
  extractFilenameFromContentDisposition,
  formatDeviceMode,
  formatElapsed,
  formatMeetingDate,
  formatSegmentLine,
  mergeSegments,
  nextReconnectDelayMs,
  resetLiveSession,
  shouldAutoScroll,
  upsertVoice,
} from "../../src/web/static/state.js";

test("formatElapsed formats seconds as mm:ss or hh:mm:ss", () => {
  assert.equal(formatElapsed(0), "00:00");
  assert.equal(formatElapsed(-5), "00:00");
  assert.equal(formatElapsed(Number.NaN), "00:00");
  assert.equal(formatElapsed(5.9), "00:05");
  assert.equal(formatElapsed(65), "01:05");
  assert.equal(formatElapsed(3599), "59:59");
  assert.equal(formatElapsed(3600), "01:00:00");
  assert.equal(formatElapsed(3725), "01:02:05");
});

test("formatDeviceMode maps cuda to GPU and cpu to CPU with optional details", () => {
  assert.equal(formatDeviceMode("cuda"), "GPU");
  assert.equal(formatDeviceMode("CUDA"), "GPU");
  assert.equal(formatDeviceMode("cpu"), "CPU");
  assert.equal(formatDeviceMode(""), "CPU");
  assert.equal(
    formatDeviceMode("cuda", { whisperModel: "large-v3-turbo", fellBackToCpu: false }),
    "GPU · large-v3-turbo",
  );
  assert.equal(
    formatDeviceMode("cpu", { whisperModel: "small", fellBackToCpu: true }),
    "CPU · small · fallback CPU",
  );
});

test("formatMeetingDate formats valid ISO strings and handles invalid input safely", () => {
  const formatted = formatMeetingDate("2026-12-18T14:30:00Z");
  assert.match(formatted, /\d{2}\/\d{2}\/2026/);
  assert.equal(formatMeetingDate(""), "Data indisponível");
  assert.equal(formatMeetingDate(null), "Data indisponível");
  assert.equal(formatMeetingDate("not-a-date"), "not-a-date");
});

test("formatSegmentLine renders [mm:ss] Nome: fala consistently", () => {
  assert.equal(
    formatSegmentLine({
      mm_ss: "00:12",
      speaker_name: "Ana",
      texto: "Bom dia a todos.",
    }),
    "[00:12] Ana: Bom dia a todos.",
  );

  assert.equal(
    formatSegmentLine({
      t_ini: 75,
      t_falante: "Voz 2",
      text: "Vamos começar.",
    }),
    "[01:15] Voz 2: Vamos começar.",
  );

  assert.equal(
    formatSegmentLine({
      t_ini: 0,
      voice_id: null,
      texto: "Sem diarização.",
    }),
    "[00:00] Desconhecido: Sem diarização.",
  );
});

test("mergeSegments deduplicates by id and sorts by (t_ini, id)", () => {
  const existing = [
    { id: 2, t_ini: 12.0, speaker_name: "Voz 1", texto: "Segunda fala" },
    { id: 1, t_ini: 5.0, speaker_name: "Voz 1", texto: "Primeira fala" },
  ];
  const incoming = [
    { id: 2, t_ini: 12.0, speaker_name: "Carlos", texto: "Segunda fala" },
    { id: 3, t_ini: 12.0, speaker_name: "Voz 2", texto: "Mesma marca temporal" },
    { id: 0, t_ini: 2.0, speaker_name: "Voz 1", texto: "Abertura" },
  ];

  const merged = mergeSegments(existing, incoming);
  assert.deepEqual(
    merged.map((s) => s.id),
    [0, 1, 2, 3],
  );
  assert.equal(merged.find((s) => s.id === 2).speaker_name, "Carlos");
  // Ensure input array was not mutated.
  assert.equal(existing.length, 2);
});

test("upsertVoice orders voices, flags unenrolled voices and ignores null voice_id", () => {
  let voices = [];
  voices = upsertVoice(voices, { voice_id: null, speaker_name: "Desconhecido" });
  voices = upsertVoice(voices, { voice_id: "   ", speaker_name: "Desconhecido" });
  assert.equal(voices.length, 0);

  voices = upsertVoice(voices, {
    voice_id: "Voz 10",
    speaker_name: "Voz 10",
    is_enrolled: false,
    sample_count: 1,
  });
  voices = upsertVoice(voices, {
    voice_id: "Voz 2",
    speaker_name: "Voz 2",
    is_enrolled: false,
    sample_count: 2,
  });
  voices = upsertVoice(voices, {
    voice_id: "Voz 1",
    display_name: "Alice",
    speaker_name: "Alice",
    is_enrolled: true,
    sample_count: 4,
  });

  assert.deepEqual(
    voices.map((v) => v.voice_id),
    ["Voz 1", "Voz 2", "Voz 10"],
  );
  assert.equal(voices[0].isNew, false);
  assert.equal(voices[0].needsIdentification, false);
  assert.equal(voices[1].isNew, true);
  assert.equal(voices[1].needsIdentification, true);

  // Updating an existing voice does not duplicate it.
  voices = upsertVoice(voices, { voice_id: "Voz 2", sample_count: 5 });
  assert.equal(voices.length, 3);
  assert.equal(voices[1].sample_count, 5);
});

test("applyVoiceRename retroactively updates all previous segments in live and detail views", () => {
  const initial = createInitialState();
  initial.liveMeetingId = 42;
  initial.liveVoices = [
    { voice_id: "Voz 1", display_name: null, speaker_name: "Voz 1", is_enrolled: false },
    { voice_id: "Voz 2", display_name: null, speaker_name: "Voz 2", is_enrolled: false },
  ];
  initial.liveSegments = [
    { id: 1, meeting_id: 42, t_ini: 1.0, voice_id: "Voz 1", speaker_name: "Voz 1", t_falante: "Voz 1", texto: "Oi" },
    { id: 2, meeting_id: 42, t_ini: 4.0, voice_id: "Voz 2", speaker_name: "Voz 2", t_falante: "Voz 2", texto: "Olá" },
    { id: 3, meeting_id: 42, t_ini: 8.0, voice_id: "Voz 1", speaker_name: "Voz 1", t_falante: "Voz 1", texto: "Tudo bem?" },
  ];
  initial.selectedMeetingDetail = {
    id: 42,
    titulo: "Sprint",
    voices: [...initial.liveVoices],
    segments: [...initial.liveSegments],
  };

  const updated = applyVoiceRename(initial, {
    meetingId: 42,
    voiceId: "Voz 1",
    newName: "  João Silva  ",
  });

  assert.equal(updated.liveVoices[0].display_name, "João Silva");
  assert.equal(updated.liveVoices[0].speaker_name, "João Silva");
  assert.equal(updated.liveVoices[0].is_enrolled, true);
  assert.equal(updated.liveVoices[0].isNew, false);

  assert.equal(updated.liveSegments[0].speaker_name, "João Silva");
  assert.equal(updated.liveSegments[0].t_falante, "João Silva");
  assert.equal(updated.liveSegments[1].speaker_name, "Voz 2");
  assert.equal(updated.liveSegments[2].speaker_name, "João Silva");
  assert.equal(updated.liveSegments[2].t_falante, "João Silva");

  assert.equal(updated.selectedMeetingDetail.segments[0].speaker_name, "João Silva");
  assert.equal(updated.selectedMeetingDetail.segments[2].speaker_name, "João Silva");
  assert.equal(updated.selectedMeetingDetail.voices[0].is_enrolled, true);

  // Renaming another meeting must not affect liveMeetingId 42.
  const otherMeetingUpdate = applyVoiceRename(updated, {
    meetingId: 99,
    voiceId: "Voz 2",
    newName: "Outro",
  });
  assert.equal(otherMeetingUpdate.liveSegments[1].speaker_name, "Voz 2");
});

test("applyVoiceRename on historical meeting does not contaminate live state when idle or recording another meeting", () => {
  // Case 1: liveMeetingId is null (no active live session)
  const idleState = createInitialState();
  assert.equal(idleState.status.hf_token_configured, null);
  assert.equal(idleState.status.diarization_status, "idle");
  idleState.meetings = [
    {
      id: 5,
      titulo: "Histórica",
      voices: [{ voice_id: "Voz 1", display_name: null, speaker_name: "Voz 1", is_enrolled: false }],
    },
  ];
  idleState.selectedMeetingDetail = {
    id: 5,
    titulo: "Histórica",
    voices: [{ voice_id: "Voz 1", display_name: null, speaker_name: "Voz 1", is_enrolled: false }],
    segments: [
      { id: 101, meeting_id: 5, t_ini: 2.0, voice_id: "Voz 1", speaker_name: "Voz 1", t_falante: "Voz 1", texto: "Fala antiga" },
    ],
  };

  const afterIdleRename = applyVoiceRename(idleState, {
    meetingId: 5,
    voiceId: "Voz 1",
    newName: "Beatriz",
  });

  assert.equal(afterIdleRename.liveVoices.length, 0);
  assert.equal(afterIdleRename.liveSegments.length, 0);
  assert.equal(afterIdleRename.selectedMeetingDetail.voices[0].speaker_name, "Beatriz");
  assert.equal(afterIdleRename.selectedMeetingDetail.segments[0].speaker_name, "Beatriz");
  assert.equal(afterIdleRename.meetings[0].voices[0].speaker_name, "Beatriz");

  // Case 2: liveMeetingId is 10 while renaming historical meeting 5
  const activeOtherState = createInitialState();
  activeOtherState.liveMeetingId = 10;
  activeOtherState.liveVoices = [
    { voice_id: "Voz 1", display_name: null, speaker_name: "Voz 1", is_enrolled: false },
  ];
  activeOtherState.liveSegments = [
    { id: 201, meeting_id: 10, t_ini: 1.0, voice_id: "Voz 1", speaker_name: "Voz 1", t_falante: "Voz 1", texto: "Fala ao vivo" },
  ];
  activeOtherState.selectedMeetingDetail = {
    id: 5,
    titulo: "Histórica",
    voices: [{ voice_id: "Voz 1", display_name: null, speaker_name: "Voz 1", is_enrolled: false }],
    segments: [
      { id: 101, meeting_id: 5, t_ini: 2.0, voice_id: "Voz 1", speaker_name: "Voz 1", t_falante: "Voz 1", texto: "Fala antiga" },
    ],
  };

  const afterActiveOtherRename = applyVoiceRename(activeOtherState, {
    meetingId: 5,
    voiceId: "Voz 1",
    newName: "Beatriz",
  });

  assert.equal(afterActiveOtherRename.liveVoices[0].speaker_name, "Voz 1");
  assert.equal(afterActiveOtherRename.liveSegments[0].speaker_name, "Voz 1");
  assert.equal(afterActiveOtherRename.selectedMeetingDetail.voices[0].speaker_name, "Beatriz");
  assert.equal(afterActiveOtherRename.selectedMeetingDetail.segments[0].speaker_name, "Beatriz");
});

test("shouldAutoScroll detects proximity to bottom within threshold", () => {
  assert.equal(shouldAutoScroll(1000, 600, 400), true);
  assert.equal(shouldAutoScroll(1000, 560, 400, 48), true);
  assert.equal(shouldAutoScroll(1000, 500, 400, 48), false);
});

test("nextReconnectDelayMs grows exponentially and caps at maxMs", () => {
  assert.equal(nextReconnectDelayMs(0), 1000);
  assert.equal(nextReconnectDelayMs(1), 2000);
  assert.equal(nextReconnectDelayMs(2), 4000);
  assert.equal(nextReconnectDelayMs(3), 8000);
  assert.equal(nextReconnectDelayMs(4), 15000);
  assert.equal(nextReconnectDelayMs(10), 15000);
});

test("extractFilenameFromContentDisposition parses quoted, RFC5987 and fallback filenames", () => {
  assert.equal(
    extractFilenameFromContentDisposition(
      'attachment; filename="2026-12-18_alinhamento.txt"',
      "fallback.txt",
    ),
    "2026-12-18_alinhamento.txt",
  );

  assert.equal(
    extractFilenameFromContentDisposition(
      "attachment; filename*=UTF-8''reuni%C3%A3o-q4.md",
      "fallback.md",
    ),
    "reunião-q4.md",
  );

  assert.equal(
    extractFilenameFromContentDisposition('attachment; filename="../segredo.txt"', "fallback.txt"),
    ".._segredo.txt",
  );

  assert.equal(extractFilenameFromContentDisposition("", "fallback.txt"), "fallback.txt");
});

test("createInitialState initializes microphone status fields with safe defaults", () => {
  const initial = createInitialState();
  assert.equal(initial.status.capture_mic_default, false);
  assert.equal(initial.status.capture_mic, false);
  assert.equal(initial.status.mic_status, "disabled");
  assert.equal(initial.status.source, null);
});

test("mergeSegments interleaves microphone and sink segments chronologically without polluting voices", () => {
  const sinkSeg = {
    id: 1,
    t_ini: 5.0,
    voice_id: "Voz 1",
    speaker_name: "Voz 1",
    texto: "Fala remota",
  };
  const micSeg = {
    id: 2,
    t_ini: 2.0,
    voice_id: null,
    speaker_name: "Você",
    texto: "Fala local",
  };

  const merged = mergeSegments([sinkSeg], [micSeg]);
  assert.deepEqual(
    merged.map((s) => s.speaker_name),
    ["Você", "Voz 1"],
  );
  assert.equal(formatSegmentLine(merged[0]), "[00:02] Você: Fala local");

  const voices = upsertVoice([], micSeg);
  assert.equal(voices.length, 0);
});

test("resetLiveSession clears live workspace and status session fields immutably while preserving history", () => {
  const initial = createInitialState();
  initial.activeTab = "live";
  initial.wsState = "connected";
  initial.status = {
    ...initial.status,
    state: "idle",
    device: "cuda",
    whisper_model: "large-v3-turbo",
    database_available: true,
    save_wav_default: true,
    capture_mic_default: true,
    hf_token_configured: true,
    elapsed_s: 142.5,
    started_at: "2026-12-18T14:00:00Z",
    active_meeting: { id: 7, titulo: "Daily" },
    voices: [{ voice_id: "Voz 1", speaker_name: "Ana" }],
  };
  initial.liveMeetingId = 7;
  initial.liveMeetingTitle = "Daily";
  initial.liveMeetingWavPath = "/tmp/daily.wav";
  initial.liveSegments = [{ id: 1, t_ini: 1.0, texto: "Bom dia" }];
  initial.liveVoices = [{ voice_id: "Voz 1", speaker_name: "Ana" }];
  initial.meetings = [{ id: 7, titulo: "Daily", segment_count: 1 }];
  initial.selectedMeetingId = 7;
  initial.selectedMeetingDetail = { id: 7, titulo: "Daily", segments: [{ id: 1, texto: "Bom dia" }] };

  const next = resetLiveSession(initial);

  assert.notEqual(next, initial);
  assert.notEqual(next.status, initial.status);

  // Live workspace cleared
  assert.equal(next.liveMeetingId, null);
  assert.equal(next.liveMeetingTitle, "");
  assert.equal(next.liveMeetingWavPath, null);
  assert.deepEqual(next.liveSegments, []);
  assert.deepEqual(next.liveVoices, []);

  // Session status fields cleared
  assert.equal(next.status.elapsed_s, 0);
  assert.equal(next.status.started_at, null);
  assert.equal(next.status.active_meeting, null);
  assert.deepEqual(next.status.voices, []);

  // Telemetry, config and history preserved
  assert.equal(next.status.device, "cuda");
  assert.equal(next.status.whisper_model, "large-v3-turbo");
  assert.equal(next.status.database_available, true);
  assert.equal(next.status.save_wav_default, true);
  assert.equal(next.status.capture_mic_default, true);
  assert.equal(next.status.hf_token_configured, true);
  assert.equal(next.activeTab, "live");
  assert.equal(next.wsState, "connected");
  assert.deepEqual(next.meetings, initial.meetings);
  assert.equal(next.selectedMeetingId, 7);
  assert.deepEqual(next.selectedMeetingDetail, initial.selectedMeetingDetail);

  // Original state was not mutated
  assert.equal(initial.liveMeetingId, 7);
  assert.equal(initial.liveSegments.length, 1);
  assert.equal(initial.status.elapsed_s, 142.5);
  assert.equal(initial.status.voices.length, 1);

  // Null / invalid input handled safely
  assert.equal(resetLiveSession(null), null);
  assert.equal(resetLiveSession(undefined), undefined);
  assert.equal(resetLiveSession("invalid"), "invalid");
});

test("canStartNewTranscription evaluates recording state, pending actions, DB availability and live content", () => {
  // Invalid or partial input
  assert.equal(canStartNewTranscription(null), false);
  assert.equal(canStartNewTranscription(undefined), false);
  assert.equal(canStartNewTranscription({}), false);

  // Idle empty workspace
  const idleEmpty = createInitialState();
  assert.equal(canStartNewTranscription(idleEmpty), false);

  // Recording even with empty workspace
  const recordingEmpty = createInitialState();
  recordingEmpty.status.state = "recording";
  assert.equal(canStartNewTranscription(recordingEmpty), true);

  // Pending action blocks
  assert.equal(canStartNewTranscription(recordingEmpty, { recordingActionPending: true }), false);

  // Stopping blocks
  const stopping = createInitialState();
  stopping.status.state = "stopping";
  stopping.liveMeetingId = 1;
  assert.equal(canStartNewTranscription(stopping), false);

  // Database unavailable blocks even when recording or with content
  const dbDown = createInitialState();
  dbDown.status.state = "recording";
  dbDown.status.database_available = false;
  dbDown.liveMeetingId = 1;
  assert.equal(canStartNewTranscription(dbDown), false);

  // Idle with liveMeetingId (including falsy numeric 0)
  const idleWithMeeting = createInitialState();
  idleWithMeeting.liveMeetingId = 12;
  assert.equal(canStartNewTranscription(idleWithMeeting), true);

  const idleWithZeroMeetingId = createInitialState();
  idleWithZeroMeetingId.liveMeetingId = 0;
  assert.equal(canStartNewTranscription(idleWithZeroMeetingId), true);

  // Idle with liveSegments only
  const idleWithSegments = createInitialState();
  idleWithSegments.liveSegments = [{ id: 1, texto: "Oi" }];
  assert.equal(canStartNewTranscription(idleWithSegments), true);

  // Idle with liveVoices only
  const idleWithVoices = createInitialState();
  idleWithVoices.liveVoices = [{ voice_id: "Voz 1" }];
  assert.equal(canStartNewTranscription(idleWithVoices), true);

  // Error state without content vs with content
  const errorEmpty = createInitialState();
  errorEmpty.status.state = "error";
  assert.equal(canStartNewTranscription(errorEmpty), false);

  const errorWithContent = createInitialState();
  errorWithContent.status.state = "error";
  errorWithContent.liveSegments = [{ id: 2, texto: "Fala antes do erro" }];
  assert.equal(canStartNewTranscription(errorWithContent), true);
});

test("applyVoiceRename merges duplicate voices in live view, updates status.voices and is idempotent", () => {
  const initial = createInitialState();
  initial.liveMeetingId = 10;
  initial.liveVoices = [
    {
      voice_id: "Voz 1",
      display_name: "Ana",
      speaker_name: "Ana",
      is_enrolled: true,
      sample_count: 2,
      total_speech_s: 5.0,
    },
    {
      voice_id: "Voz 2",
      display_name: null,
      speaker_name: "Voz 2",
      is_enrolled: false,
      sample_count: 1,
      total_speech_s: 2.5,
    },
  ];
  initial.status.voices = initial.liveVoices.map((v) => ({ ...v }));
  initial.liveSegments = [
    { id: 1, meeting_id: 10, t_ini: 1.0, voice_id: "Voz 1", speaker_name: "Ana", t_falante: "Ana", is_enrolled: true, texto: "Oi" },
    { id: 2, meeting_id: 10, t_ini: 4.0, voice_id: "Voz 2", speaker_name: "Voz 2", t_falante: "Voz 2", is_enrolled: false, texto: "Tudo bem" },
  ];

  const payload = {
    meetingId: 10,
    voiceId: "Voz 1",
    newName: "Ana",
    mergedFromVoiceId: "Voz 2",
    mergedIntoVoiceId: "Voz 1",
    targetVoice: {
      voice_id: "Voz 1",
      display_name: "Ana",
      speaker_name: "Ana",
      is_enrolled: true,
      sample_count: 3,
      total_speech_s: 7.5,
    },
  };

  const afterRest = applyVoiceRename(initial, payload);
  assert.deepEqual(
    afterRest.liveVoices.map((v) => v.voice_id),
    ["Voz 1"],
  );
  assert.equal(afterRest.liveVoices[0].sample_count, 3);
  assert.equal(afterRest.liveVoices[0].total_speech_s, 7.5);
  assert.deepEqual(
    afterRest.status.voices.map((v) => v.voice_id),
    ["Voz 1"],
  );
  assert.equal(afterRest.liveSegments[1].voice_id, "Voz 1");
  assert.equal(afterRest.liveSegments[1].speaker_name, "Ana");
  assert.equal(afterRest.liveSegments[1].t_falante, "Ana");
  assert.equal(afterRest.liveSegments[1].is_enrolled, true);

  // Applying the same event again (WS broadcast after REST) is idempotent
  const afterWs = applyVoiceRename(afterRest, payload);
  assert.equal(afterWs.liveVoices.length, 1);
  assert.equal(afterWs.liveVoices[0].sample_count, 3);
  assert.equal(afterWs.liveVoices[0].total_speech_s, 7.5);

  // Fallback sum without targetVoice is also idempotent on repeated application
  const withoutServerTarget = applyVoiceRename(initial, {
    meetingId: 10,
    voiceId: "Voz 1",
    newName: "Ana",
    mergedFromVoiceId: "Voz 2",
    mergedIntoVoiceId: "Voz 1",
  });
  assert.equal(withoutServerTarget.liveVoices[0].sample_count, 3);
  assert.equal(withoutServerTarget.liveVoices[0].total_speech_s, 7.5);
  const repeatedWithoutServerTarget = applyVoiceRename(withoutServerTarget, {
    meetingId: 10,
    voiceId: "Voz 1",
    newName: "Ana",
    mergedFromVoiceId: "Voz 2",
    mergedIntoVoiceId: "Voz 1",
  });
  assert.equal(repeatedWithoutServerTarget.liveVoices[0].sample_count, 3);
  assert.equal(repeatedWithoutServerTarget.liveVoices[0].total_speech_s, 7.5);
});

test("applyVoiceRename merges historical meeting voices without affecting live tab", () => {
  const initial = createInitialState();
  initial.liveMeetingId = 99;
  initial.liveVoices = [
    { voice_id: "Voz 1", display_name: null, speaker_name: "Voz 1", is_enrolled: false, sample_count: 1, total_speech_s: 2.0 },
    { voice_id: "Voz 2", display_name: null, speaker_name: "Voz 2", is_enrolled: false, sample_count: 1, total_speech_s: 2.0 },
  ];
  initial.liveSegments = [
    { id: 100, meeting_id: 99, t_ini: 1.0, voice_id: "Voz 2", speaker_name: "Voz 2", t_falante: "Voz 2", texto: "Ao vivo" },
  ];
  initial.meetings = [
    {
      id: 5,
      titulo: "Histórica",
      voices: [
        { voice_id: "Voz 1", display_name: "Carlos", speaker_name: "Carlos", is_enrolled: true, sample_count: 2, total_speech_s: 4.0 },
        { voice_id: "Voz 2", display_name: null, speaker_name: "Voz 2", is_enrolled: false, sample_count: 1, total_speech_s: 2.0 },
      ],
    },
  ];
  initial.selectedMeetingDetail = {
    id: 5,
    titulo: "Histórica",
    voices: initial.meetings[0].voices.map((v) => ({ ...v })),
    segments: [
      { id: 1, meeting_id: 5, t_ini: 1.0, voice_id: "Voz 1", speaker_name: "Carlos", t_falante: "Carlos", texto: "A" },
      { id: 2, meeting_id: 5, t_ini: 3.0, voice_id: "Voz 2", speaker_name: "Voz 2", t_falante: "Voz 2", texto: "B" },
    ],
  };

  const next = applyVoiceRename(initial, {
    meetingId: 5,
    voiceId: "Voz 1",
    newName: "Carlos",
    mergedFromVoiceId: "Voz 2",
    mergedIntoVoiceId: "Voz 1",
  });

  // Historical detail and meetings list are merged
  assert.deepEqual(
    next.selectedMeetingDetail.voices.map((v) => v.voice_id),
    ["Voz 1"],
  );
  assert.equal(next.selectedMeetingDetail.voices[0].sample_count, 3);
  assert.equal(next.selectedMeetingDetail.segments[1].voice_id, "Voz 1");
  assert.equal(next.selectedMeetingDetail.segments[1].speaker_name, "Carlos");
  assert.deepEqual(
    next.meetings[0].voices.map((v) => v.voice_id),
    ["Voz 1"],
  );

  // Live meeting 99 is completely untouched
  assert.deepEqual(
    next.liveVoices.map((v) => v.voice_id),
    ["Voz 1", "Voz 2"],
  );
  assert.equal(next.liveSegments[0].voice_id, "Voz 2");
  assert.equal(next.liveSegments[0].speaker_name, "Voz 2");
});
