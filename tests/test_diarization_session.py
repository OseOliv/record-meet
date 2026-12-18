"""Tests for SpeakerDiarizationSession (enrollment, retroactive updates, degraded mode, stream)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

import numpy as np
import pytest

from diarization.engine import PyannoteDiarizer
from diarization.models import (
    DiarizationConfig,
    DiarizationStatusEvent,
    DiarizedSegment,
    GatedModelAccessError,
    MissingHFTokenError,
    VoiceDetectedEvent,
    VoiceNotFoundError,
    VoiceRenamedEvent,
)
from diarization.session import SpeakerDiarizationSession
from transcription.models import TranscribedSegment


class _VectorMapExtractor:
    """Fake embedding extractor that returns a speaker vector keyed by the audio's first sample."""

    def __init__(self, mapping: dict[int, np.ndarray]) -> None:
        self._mapping = mapping

    def __call__(self, waveform: Any) -> np.ndarray:
        key = int(round(float(waveform[0, 0, 0].item()) * 10))
        return self._mapping[key][None, :]


class _MinimalPipeline:
    def __init__(self, embedding: Any) -> None:
        self._embedding = embedding

    def to(self, _device: Any) -> _MinimalPipeline:
        return self


def _energy_speech_detector(
    audio: np.ndarray,
    *,
    sampling_rate: int = 16000,
) -> list[dict[str, int]]:
    frame = max(1, int(round(sampling_rate * 0.02)))
    spans: list[dict[str, int]] = []
    start: int | None = None
    for idx in range(0, audio.size, frame):
        chunk = audio[idx : idx + frame]
        active = bool(chunk.size and float(np.sqrt(np.mean(np.square(chunk)))) >= 1e-3)
        if active and start is None:
            start = idx
        elif not active and start is not None:
            spans.append({"start": start, "end": idx})
            start = None
    if start is not None:
        spans.append({"start": start, "end": audio.size})
    return spans


def _make_segment(
    sequence: int,
    t_ini: float,
    t_fim: float,
    text: str,
    *,
    speaker_code: int = 1,
    duration_samples: int | None = None,
    audio: np.ndarray | None = None,
) -> TranscribedSegment:
    if audio is None:
        samples = (
            duration_samples
            if duration_samples is not None
            else max(1, int(round((t_fim - t_ini) * 16000)))
        )
        audio = np.full(samples, speaker_code / 10.0, dtype=np.float32)
    return TranscribedSegment(
        sequence=sequence,
        t_ini=t_ini,
        t_fim=t_fim,
        text=text,
        audio=audio,
        sample_rate=16000,
        language="pt",
    )


def _make_diarizer(
    mapping: dict[int, np.ndarray],
    *,
    config: DiarizationConfig | None = None,
) -> PyannoteDiarizer:
    cfg = config or DiarizationConfig(device="cpu", hf_token="hf_valid_token")
    pipeline = _MinimalPipeline(_VectorMapExtractor(mapping))
    return PyannoteDiarizer(
        cfg,
        pipeline_factory=lambda *_a, **_kw: pipeline,
        speech_detector=_energy_speech_detector,
    )


class TestDegradedAndStrictModes:
    def test_missing_hf_token_enters_degraded_mode_without_blocking_transcription(self) -> None:
        statuses: list[DiarizationStatusEvent] = []
        emitted: list[DiarizedSegment] = []

        session = SpeakerDiarizationSession(
            DiarizationConfig(device="cpu", hf_token=None, allow_degraded_mode=True),
            on_status=statuses.append,
            on_segment=emitted.append,
        )
        resolution = session.load_sync()
        assert resolution is None
        assert session.is_degraded is True
        assert session.degraded_reason is not None
        assert len(statuses) == 1
        assert statuses[0].status == "degraded"
        assert statuses[0].error_code == "missing_hf_token"

        seg = _make_segment(0, 1.0, 3.0, "Olá equipe")
        diarized = session.process_segment_sync(seg)
        assert diarized.degraded is True
        assert diarized.voice_id is None
        assert diarized.speaker_name == "Desconhecido"
        assert diarized.text == "Olá equipe"
        assert diarized.t_ini == 1.0 and diarized.t_fim == 3.0
        assert len(emitted) == 1
        assert len(session.segments) == 1

    def test_gated_model_error_enters_degraded_mode_on_first_segment(self) -> None:
        statuses: list[DiarizationStatusEvent] = []
        diarizer = PyannoteDiarizer(
            DiarizationConfig(device="cpu", hf_token="hf_valid", allow_degraded_mode=True),
            pipeline_factory=lambda *_a, **_kw: None,
        )
        session = SpeakerDiarizationSession(diarizer=diarizer, on_status=statuses.append)

        diarized = session.process_segment_sync(_make_segment(0, 0.0, 2.0, "Teste"))
        assert session.is_degraded is True
        assert diarized.degraded is True
        assert diarized.speaker_name == "Desconhecido"
        assert statuses[0].status == "degraded"
        assert statuses[0].error_code == "gated_model_access"

    def test_strict_mode_emits_error_status_and_propagates_exception(self) -> None:
        statuses: list[DiarizationStatusEvent] = []
        session = SpeakerDiarizationSession(
            DiarizationConfig(device="cpu", hf_token=None, allow_degraded_mode=False),
            on_status=statuses.append,
        )
        with pytest.raises(MissingHFTokenError):
            session.load_sync()
        assert session.is_degraded is False
        assert statuses[0].status == "error"
        assert statuses[0].error_code == "missing_hf_token"

        strict_gated = SpeakerDiarizationSession(
            diarizer=PyannoteDiarizer(
                DiarizationConfig(device="cpu", hf_token="hf_valid", allow_degraded_mode=False),
                pipeline_factory=lambda *_a, **_kw: None,
            )
        )
        with pytest.raises(GatedModelAccessError):
            strict_gated.load_sync()


class TestMultiSpeakerAndEnrollment:
    def test_three_speakers_short_utterance_and_retroactive_enrollment(self) -> None:
        mapping = {
            1: np.array([1.0, 0.0, 0.0], dtype=np.float32),
            2: np.array([0.0, 1.0, 0.0], dtype=np.float32),
            3: np.array([0.0, 0.0, 1.0], dtype=np.float32),
        }
        detected: list[VoiceDetectedEvent] = []
        renamed: list[VoiceRenamedEvent] = []
        statuses: list[DiarizationStatusEvent] = []

        session = SpeakerDiarizationSession(
            diarizer=_make_diarizer(mapping),
            on_voice_detected=detected.append,
            on_voice_renamed=renamed.append,
            on_status=statuses.append,
        )

        s0 = session.process_segment_sync(_make_segment(0, 0.0, 2.0, "Oi", speaker_code=1))
        s1 = session.process_segment_sync(_make_segment(1, 2.0, 5.2, "Tudo bem?", speaker_code=2))
        s2 = session.process_segment_sync(_make_segment(2, 5.2, 7.2, "Sim!", speaker_code=1))
        # Short utterance (< 0.4s) should NOT create a spurious voice
        s3 = session.process_segment_sync(
            _make_segment(3, 7.2, 7.4, "hm", speaker_code=3, duration_samples=3200)
        )
        s4 = session.process_segment_sync(_make_segment(4, 8.0, 11.5, "Vamos lá", speaker_code=3))

        assert statuses[0].status == "ready"
        assert s0.voice_id == "Voz 1" and s0.is_new_voice is True
        assert s1.voice_id == "Voz 2" and s1.is_new_voice is True
        assert s2.voice_id == "Voz 1" and s2.is_new_voice is False
        assert s3.voice_id is None and s3.speaker_name == "Desconhecido" and s3.degraded is False
        assert s4.voice_id == "Voz 3" and s4.is_new_voice is True
        assert [ev.voice_id for ev in detected] == ["Voz 1", "Voz 2", "Voz 3"]

        # Enroll Voz 1 -> "Ana" and verify retroactive update of s0 and s2
        centroid_before = session.registry.get_voice("Voz 1").centroid.copy()  # type: ignore[union-attr]
        rename_event = session.enroll_voice_sync("Voz 1", "Ana")
        assert rename_event.voice_id == "Voz 1"
        assert rename_event.previous_name == "Voz 1"
        assert rename_event.new_name == "Ana"
        assert rename_event.updated_segment_sequences == (0, 2)
        assert rename_event.updated_count == 2
        assert len(renamed) == 1

        history = session.segments
        assert history[0].speaker_name == "Ana" and history[0].is_enrolled is True
        assert history[0].voice_id == "Voz 1"
        assert history[1].speaker_name == "Voz 2" and history[1].is_enrolled is False
        assert history[2].speaker_name == "Ana" and history[2].is_enrolled is True
        assert history[3].voice_id is None and history[3].speaker_name == "Desconhecido"
        assert np.allclose(
            session.registry.get_voice("Voz 1").centroid,  # type: ignore[union-attr]
            centroid_before,
        )

        # Future segment from speaker 1 automatically uses "Ana"
        s5 = session.process_segment_sync(_make_segment(5, 9.0, 11.0, "Perfeito", speaker_code=1))
        assert s5.voice_id == "Voz 1"
        assert s5.speaker_name == "Ana"
        assert s5.is_enrolled is True

        # Second rename: "Ana" -> "Ana Silva" updates all 3 segments retroactively
        rename_event_2 = session.enroll_voice_sync("Voz 1", "Ana Silva")
        assert rename_event_2.previous_name == "Ana"
        assert rename_event_2.new_name == "Ana Silva"
        assert rename_event_2.updated_segment_sequences == (0, 2, 5)
        assert rename_event_2.updated_count == 3
        for idx in (0, 2, 5):
            assert session.segments[idx].speaker_name == "Ana Silva"
            assert session.segments[idx].voice_id == "Voz 1"

        # Enrolling Voz 2 with the same name ("  ana silva  ") merges Voz 2 into Voz 1
        merge_event = session.enroll_voice_sync("Voz 2", "  ana silva  ")
        assert merge_event.is_merged is True
        assert merge_event.voice_id == "Voz 1"
        assert merge_event.merged_from_voice_id == "Voz 2"
        assert merge_event.merged_into_voice_id == "Voz 1"
        assert merge_event.new_name == "Ana Silva"
        assert session.resolve_voice_id("Voz 2") == "Voz 1"
        assert session.registry.get_voice("Voz 2") is None
        assert session.segments[1].voice_id == "Voz 1"
        assert session.segments[1].speaker_name == "Ana Silva"
        assert session.segments[1].is_enrolled is True


class TestAsyncStreamAndCancellation:
    def test_async_process_stream_with_async_callbacks_and_enroll(self) -> None:
        mapping = {
            1: np.array([1.0, 0.0], dtype=np.float32),
            2: np.array([0.0, 1.0], dtype=np.float32),
        }
        seen_segments: list[int] = []
        seen_voices: list[str] = []
        seen_renames: list[str] = []

        async def on_seg(seg: DiarizedSegment) -> None:
            seen_segments.append(seg.sequence)

        async def on_voice(ev: VoiceDetectedEvent) -> None:
            seen_voices.append(ev.voice_id)

        async def on_rename(ev: VoiceRenamedEvent) -> None:
            seen_renames.append(ev.new_name)

        async def source_stream() -> AsyncIterator[TranscribedSegment]:
            yield _make_segment(0, 0.0, 2.0, "Primeira fala", speaker_code=1)
            yield _make_segment(1, 2.0, 5.5, "Segunda fala", speaker_code=2)

        async def scenario() -> None:
            session = SpeakerDiarizationSession(
                diarizer=_make_diarizer(mapping),
                on_segment=on_seg,
                on_voice_detected=on_voice,
                on_voice_renamed=on_rename,
            )
            results = [seg async for seg in session.process_stream(source_stream())]
            assert [r.voice_id for r in results] == ["Voz 1", "Voz 2"]

            ev = await session.enroll_voice("Voz 2", "Bruno")
            assert ev.updated_segment_sequences == (1,)
            assert session.segments[1].speaker_name == "Bruno"

        asyncio.run(scenario())
        assert seen_segments == [0, 1]
        assert seen_voices == ["Voz 1", "Voz 2"]
        assert seen_renames == ["Bruno"]

    def test_async_stream_propagates_cancellation_cleanly(self) -> None:
        mapping = {1: np.array([1.0, 0.0], dtype=np.float32)}
        session = SpeakerDiarizationSession(diarizer=_make_diarizer(mapping))

        async def slow_stream() -> AsyncIterator[TranscribedSegment]:
            yield _make_segment(0, 0.0, 1.0, "Início", speaker_code=1)
            await asyncio.sleep(10.0)
            yield _make_segment(1, 1.0, 2.0, "Nunca chega", speaker_code=1)

        async def scenario() -> list[DiarizedSegment]:
            collected: list[DiarizedSegment] = []

            async def consumer() -> None:
                async for seg in session.process_stream(slow_stream()):
                    collected.append(seg)

            task = asyncio.create_task(consumer())
            while not collected:
                await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return collected

        collected = asyncio.run(scenario())
        assert len(collected) == 1
        assert collected[0].sequence == 0

    def test_async_callback_reentrant_enroll_does_not_deadlock(self) -> None:
        mapping = {1: np.array([1.0, 0.0], dtype=np.float32)}
        order: list[str] = []
        session_holder: list[SpeakerDiarizationSession] = []

        async def on_status(ev: DiarizationStatusEvent) -> None:
            order.append(f"status:{ev.status}")

        async def on_voice(ev: VoiceDetectedEvent) -> None:
            order.append(f"voice_detected:{ev.voice_id}")
            await session_holder[0].enroll_voice(ev.voice_id, "Ana")

        async def on_rename(ev: VoiceRenamedEvent) -> None:
            order.append(f"voice_renamed:{ev.new_name}:{ev.updated_count}")

        async def on_seg(seg: DiarizedSegment) -> None:
            order.append(f"segment:{seg.sequence}")

        async def scenario() -> None:
            session = SpeakerDiarizationSession(
                diarizer=_make_diarizer(mapping),
                on_status=on_status,
                on_voice_detected=on_voice,
                on_voice_renamed=on_rename,
                on_segment=on_seg,
            )
            session_holder.append(session)

            await asyncio.wait_for(
                session.process_segment(_make_segment(0, 0.0, 2.0, "Olá", speaker_code=1)),
                timeout=2.0,
            )
            voice = session.registry.get_voice("Voz 1")
            assert voice is not None
            assert voice.speaker_name == "Ana"
            assert session.segments[0].speaker_name == "Ana"
            assert session.segments[0].is_enrolled is True

        asyncio.run(scenario())
        assert order == [
            "status:ready",
            "voice_detected:Voz 1",
            "voice_renamed:Ana:1",
            "segment:0",
        ]


class TestVoiceStabilityAndDiagnosticLogs:
    def test_single_speaker_with_moderate_variation_and_short_interjections_stays_voz_1(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        base = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        # Moderate variations (~0.60 - 0.68 cosine similarity against base/centroid)
        var_68 = np.array([0.68, float(np.sqrt(1.0 - 0.68**2)), 0.0], dtype=np.float32)
        var_65 = np.array([0.65, 0.0, float(np.sqrt(1.0 - 0.65**2))], dtype=np.float32)
        # Noisy short interjection (< 1.5s) with low similarity (~0.25)
        noisy_short = np.array([0.25, float(np.sqrt(1.0 - 0.25**2)), 0.0], dtype=np.float32)

        mapping = {
            1: base,
            2: var_68,
            3: var_65,
            4: noisy_short,
        }
        detected: list[VoiceDetectedEvent] = []
        session = SpeakerDiarizationSession(
            diarizer=_make_diarizer(mapping),
            on_voice_detected=detected.append,
        )

        with caplog.at_level(logging.DEBUG, logger="diarization.session"):
            s0 = session.process_segment_sync(
                _make_segment(0, 0.0, 2.5, "Olá pessoal", speaker_code=1)
            )
            centroid_after_s0 = session.registry.get_voice("Voz 1").centroid.copy()  # type: ignore[union-attr]

            # Short interjection must not create Voz 2 nor drift the centroid
            s1 = session.process_segment_sync(
                _make_segment(1, 3.0, 3.8, "É isso", speaker_code=4, duration_samples=12800)
            )
            centroid_after_short = session.registry.get_voice("Voz 1").centroid.copy()  # type: ignore[union-attr]
            assert np.allclose(centroid_after_short, centroid_after_s0)

            s2 = session.process_segment_sync(
                _make_segment(2, 5.0, 7.5, "Continuando o assunto", speaker_code=2)
            )
            s3 = session.process_segment_sync(
                _make_segment(3, 9.0, 11.5, "Fechando o ponto", speaker_code=3)
            )

        assert [s.voice_id for s in (s0, s1, s2, s3)] == ["Voz 1", "Voz 1", "Voz 1", "Voz 1"]
        assert len(detected) == 1
        assert detected[0].voice_id == "Voz 1"
        assert len(session.voices) == 1
        assert session.voices[0].sample_count == 3

        assert "similarity=" in caplog.text
        assert "duration_s=" in caplog.text
        assert "voice_id=Voz 1" in caplog.text
        assert "is_new_voice=True" in caplog.text
        assert "is_new_voice=False" in caplog.text
        assert "centroid_updated=False" in caplog.text

    def test_two_distinct_speakers_alternating_are_separated_cleanly(self) -> None:
        mapping = {
            1: np.array([1.0, 0.0, 0.0], dtype=np.float32),
            2: np.array([0.0, 1.0, 0.0], dtype=np.float32),
        }
        detected: list[VoiceDetectedEvent] = []
        session = SpeakerDiarizationSession(
            diarizer=_make_diarizer(mapping),
            on_voice_detected=detected.append,
        )

        # Clearly distinct long turn (>= 3.0s) separates speaker 2 immediately
        s0 = session.process_segment_sync(_make_segment(0, 0.0, 2.0, "Bom dia", speaker_code=1))
        s1 = session.process_segment_sync(_make_segment(1, 2.5, 5.8, "Bom dia!", speaker_code=2))
        s2 = session.process_segment_sync(
            _make_segment(2, 6.0, 8.0, "Vamos começar", speaker_code=1)
        )
        s3 = session.process_segment_sync(
            _make_segment(3, 8.5, 10.5, "Com certeza", speaker_code=2)
        )

        assert [s.voice_id for s in (s0, s1, s2, s3)] == ["Voz 1", "Voz 2", "Voz 1", "Voz 2"]
        assert [ev.voice_id for ev in detected] == ["Voz 1", "Voz 2"]

    def test_isolated_outlier_does_not_split_and_consistent_second_speaker_confirms(self) -> None:
        base = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        outlier = np.array([0.42, float(np.sqrt(1.0 - 0.42**2)), 0.0], dtype=np.float32)
        speaker2 = np.array([0.38, 0.0, float(np.sqrt(1.0 - 0.38**2))], dtype=np.float32)
        mapping = {1: base, 2: outlier, 3: speaker2}
        detected: list[VoiceDetectedEvent] = []
        session = SpeakerDiarizationSession(
            diarizer=_make_diarizer(mapping),
            on_voice_detected=detected.append,
        )

        s0 = session.process_segment_sync(_make_segment(0, 0.0, 2.5, "Fala 1", speaker_code=1))
        # Single outlier does not create Voz 2
        s1 = session.process_segment_sync(_make_segment(1, 3.0, 5.0, "Ruído", speaker_code=2))
        assert s0.voice_id == "Voz 1"
        assert s1.voice_id == "Voz 1" and s1.is_new_voice is False
        assert len(session.voices) == 1

        # Consistent second speaker needs 2 hits in grey zone to confirm Voz 2
        s2 = session.process_segment_sync(_make_segment(2, 5.5, 7.5, "Oi", speaker_code=3))
        s3 = session.process_segment_sync(_make_segment(3, 8.0, 10.0, "Tudo certo", speaker_code=3))
        assert s2.voice_id == "Voz 1" and s2.is_new_voice is False
        assert s3.voice_id == "Voz 2" and s3.is_new_voice is True
        assert [ev.voice_id for ev in detected] == ["Voz 1", "Voz 2"]

    def test_short_segment_on_empty_registry_emits_unknown_without_voice_event(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mapping = {1: np.array([1.0, 0.0], dtype=np.float32)}
        detected: list[VoiceDetectedEvent] = []
        session = SpeakerDiarizationSession(
            diarizer=_make_diarizer(mapping),
            on_voice_detected=detected.append,
        )

        with caplog.at_level(logging.DEBUG, logger="diarization.session"):
            seg = session.process_segment_sync(
                _make_segment(0, 0.0, 0.9, "Alô?", speaker_code=1, duration_samples=14400)
            )

        assert seg.voice_id is None
        assert seg.speaker_name == "Desconhecido"
        assert seg.similarity is None
        assert seg.is_new_voice is False
        assert seg.degraded is False
        assert detected == []
        assert len(session.voices) == 0
        assert "voice_id=None" in caplog.text
        assert "duration_s=0.900" in caplog.text

    def test_raw_long_segment_with_short_active_speech_does_not_create_new_voice(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mapping = {
            1: np.array([1.0, 0.0], dtype=np.float32),
            2: np.array([0.0, 1.0], dtype=np.float32),
        }
        detected: list[VoiceDetectedEvent] = []
        session = SpeakerDiarizationSession(
            diarizer=_make_diarizer(mapping),
            on_voice_detected=detected.append,
        )

        # First segment: 2.0s active speech -> creates Voz 1
        s0 = session.process_segment_sync(_make_segment(0, 0.0, 2.0, "Bom dia", speaker_code=1))
        assert s0.voice_id == "Voz 1"

        # Second segment: 2.0s raw duration, but only 0.9s active speech (1.1s silence)
        padded_audio = np.concatenate(
            [
                np.zeros(8000, dtype=np.float32),
                np.full(14400, 0.2, dtype=np.float32),
                np.zeros(9600, dtype=np.float32),
            ]
        )
        with caplog.at_level(logging.DEBUG, logger="diarization.session"):
            s1 = session.process_segment_sync(
                _make_segment(1, 2.5, 4.5, "Pois é", audio=padded_audio)
            )

        assert s1.voice_id == "Voz 1"
        assert s1.is_new_voice is False
        assert len(detected) == 1
        assert len(session.voices) == 1
        assert "raw_duration_s=2.000" in caplog.text
        assert "active_duration_s=0.900" in caplog.text

    def test_enrolling_already_merged_voice_raises_not_found_and_preserves_target(self) -> None:
        mapping = {
            1: np.array([1.0, 0.0, 0.0], dtype=np.float32),
            2: np.array([0.0, 1.0, 0.0], dtype=np.float32),
        }
        session = SpeakerDiarizationSession(diarizer=_make_diarizer(mapping))

        session.process_segment_sync(_make_segment(0, 0.0, 2.5, "Olá", speaker_code=1))
        session.process_segment_sync(_make_segment(1, 3.0, 6.5, "Oi", speaker_code=2))
        assert [v.voice_id for v in session.voices] == ["Voz 1", "Voz 2"]

        session.enroll_voice_sync("Voz 1", "Ana")
        merge_event = session.enroll_voice_sync("Voz 2", "Ana")
        assert merge_event.is_merged is True
        assert merge_event.merged_from_voice_id == "Voz 2"
        assert merge_event.merged_into_voice_id == "Voz 1"

        # Late rename targeting already-merged Voz 2 must fail and leave Voz 1 intact
        with pytest.raises(VoiceNotFoundError):
            session.enroll_voice_sync("Voz 2", "Carlos")

        assert [v.voice_id for v in session.voices] == ["Voz 1"]
        voice_1 = session.registry.get_voice("Voz 1")
        assert voice_1 is not None
        assert voice_1.speaker_name == "Ana"
        assert all(
            seg.voice_id == "Voz 1" and seg.speaker_name == "Ana" for seg in session.segments
        )
        # In-flight redirect resolution must still map Voz 2 -> Voz 1
        assert session.resolve_voice_id("Voz 2") == "Voz 1"
