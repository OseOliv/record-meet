import assert from "node:assert/strict";
import test from "node:test";

import {
  applyVoiceRename,
  createInitialState,
  extractFilenameFromContentDisposition,
  formatDeviceMode,
  formatElapsed,
  formatMeetingDate,
  formatSegmentLine,
  mergeSegments,
  nextReconnectDelayMs,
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
