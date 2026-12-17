"""Unit and smoke tests for Silero VAD-guided SpeechWindowBuffer."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from audio.models import AudioChunk
from transcription.buffer import SpeechWindowBuffer
from transcription.models import TranscriptionConfig, VadConfig


def _make_chunk(
    *,
    duration_s: float = 0.2,
    timestamp_s: float = 0.0,
    sequence: int = 0,
    sample_rate: int = 48000,
    channels: int = 2,
    amplitude: float = 0.0,
) -> AudioChunk:
    n_frames = int(round(duration_s * sample_rate))
    if amplitude == 0.0:
        pcm = np.zeros((n_frames, channels), dtype=np.int16).tobytes()
    else:
        t = np.arange(n_frames, dtype=np.float32) / sample_rate
        wave = (np.sin(2.0 * np.pi * 440.0 * t) * amplitude * 32767.0).astype(np.int16)
        pcm = np.repeat(wave[:, None], channels, axis=1).tobytes()
    return AudioChunk(
        pcm_s16le=pcm,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=2,
        sequence=sequence,
        timestamp_s=timestamp_s,
        duration_s=duration_s,
        sink_name="test-sink",
    )


def _energy_detector(
    audio: np.ndarray,
    vad_options: Any = None,
    *,
    sampling_rate: int = 16000,
) -> list[dict[str, int]]:
    """Deterministic frame-energy speech detector for unit tests."""
    frame = sampling_rate // 10  # 100 ms frames
    spans: list[dict[str, int]] = []
    in_speech = False
    start = 0
    for idx in range(0, audio.size, frame):
        rms = float(np.sqrt(np.mean(audio[idx : idx + frame] ** 2))) if idx < audio.size else 0.0
        if rms > 0.1 and not in_speech:
            in_speech = True
            start = idx
        elif rms <= 0.1 and in_speech:
            in_speech = False
            spans.append({"start": start, "end": idx})
    if in_speech:
        spans.append({"start": start, "end": audio.size})
    return spans


class TestSpeechWindowBuffer:
    def test_pure_silence_emits_nothing_and_retains_small_tail(self) -> None:
        cfg = TranscriptionConfig(
            min_window_s=2.0,
            max_window_s=5.0,
            overlap_s=0.5,
            vad=VadConfig(speech_pad_ms=250, min_silence_duration_ms=500),
        )
        buf = SpeechWindowBuffer(cfg, speech_detector=_energy_detector)

        for i in range(15):  # 3.0 s of pure silence
            windows = buf.push_samples(
                np.zeros(3200, dtype=np.float32),
                timestamp_s=i * 0.2,
            )
            assert windows == []

        assert buf.buffered_duration_s <= 0.25 + 1.8
        assert buf.flush() == []

    def test_speech_followed_by_pause_emits_padded_window(self) -> None:
        cfg = TranscriptionConfig(
            min_window_s=2.0,
            max_window_s=5.0,
            overlap_s=0.5,
            vad=VadConfig(speech_pad_ms=250, min_silence_duration_ms=500),
        )
        buf = SpeechWindowBuffer(cfg, speech_detector=_energy_detector)

        # 0.0 - 1.2 s speech, 1.2 - 2.2 s silence
        emitted = []
        for i in range(11):
            is_speech = i < 6
            samples = np.full(3200, 0.5 if is_speech else 0.0, dtype=np.float32)
            emitted.extend(buf.push_samples(samples, timestamp_s=i * 0.2))

        assert len(emitted) == 1
        win = emitted[0]
        assert win.start_s == pytest.approx(0.0, abs=1e-3)
        assert win.end_s == pytest.approx(1.45, abs=1e-3)  # 1.2s + 0.25s pad
        assert win.overlap_prefix_s == 0.0
        assert win.is_forced_cut is False
        assert win.is_final is False

    def test_continuous_speech_hits_max_window_with_forced_cut_and_overlap(self) -> None:
        cfg = TranscriptionConfig(
            min_window_s=2.0,
            max_window_s=5.0,
            overlap_s=0.5,
            vad=VadConfig(speech_pad_ms=250, min_silence_duration_ms=500),
        )
        buf = SpeechWindowBuffer(cfg, speech_detector=_energy_detector)

        emitted = []
        # 5.0 s of continuous speech
        for i in range(25):
            chunk_samples = np.full(3200, 0.5, dtype=np.float32)
            emitted.extend(buf.push_samples(chunk_samples, timestamp_s=i * 0.2))

        assert len(emitted) == 1
        first = emitted[0]
        assert first.is_forced_cut is True
        assert first.start_s == pytest.approx(0.0, abs=1e-3)
        assert first.end_s == pytest.approx(5.0, abs=1e-3)
        assert first.overlap_prefix_s == 0.0
        assert buf.buffered_duration_s == pytest.approx(0.5, abs=1e-3)

        # 1.0 s more speech then flush -> second window carries 0.5 s overlap prefix
        for i in range(25, 30):
            assert buf.push_samples(np.full(3200, 0.5, dtype=np.float32), timestamp_s=i * 0.2) == []

        flushed = buf.flush()
        assert len(flushed) == 1
        second = flushed[0]
        assert second.is_final is True
        assert second.start_s == pytest.approx(4.5, abs=1e-3)
        assert second.end_s == pytest.approx(6.0, abs=1e-3)
        assert second.overlap_prefix_s == pytest.approx(0.5, abs=1e-3)

    def test_max_window_with_internal_pause_cuts_between_spans_without_forced_cut(self) -> None:
        cfg = TranscriptionConfig(
            min_window_s=2.0,
            max_window_s=5.0,
            overlap_s=0.5,
            vad=VadConfig(speech_pad_ms=200, min_silence_duration_ms=500),
        )
        buf = SpeechWindowBuffer(cfg, speech_detector=_energy_detector)

        # 0.0-2.0s speech, 2.0-2.4s short pause (< 500ms), 2.4-5.0s speech
        emitted = []
        for i in range(25):
            t = i * 0.2
            active = (t < 2.0) or (t >= 2.4)
            samples = np.full(3200, 0.5 if active else 0.0, dtype=np.float32)
            emitted.extend(buf.push_samples(samples, timestamp_s=t))

        assert len(emitted) == 1
        win = emitted[0]
        assert win.is_forced_cut is False
        assert win.start_s == pytest.approx(0.0, abs=1e-3)
        assert win.end_s == pytest.approx(2.2, abs=1e-3)  # 2.0 + 0.2 pad, before 2.4s span
        assert win.overlap_prefix_s == 0.0

        flushed = buf.flush()
        assert len(flushed) == 1
        assert flushed[0].start_s == pytest.approx(2.2, abs=1e-3)
        assert flushed[0].end_s == pytest.approx(5.0, abs=1e-3)

    def test_timestamp_discontinuity_flushes_previous_speech(self) -> None:
        cfg = TranscriptionConfig(min_window_s=2.0, max_window_s=5.0, overlap_s=0.5)
        buf = SpeechWindowBuffer(cfg, speech_detector=_energy_detector)

        # 1.0 s of speech (< min_window_s)
        for i in range(5):
            assert buf.push_samples(np.full(3200, 0.5, dtype=np.float32), timestamp_s=i * 0.2) == []

        # Jump forward by 5 seconds (e.g. sink switch)
        emitted = buf.push_samples(np.full(3200, 0.5, dtype=np.float32), timestamp_s=6.0)
        assert len(emitted) == 1
        assert emitted[0].is_final is True
        assert emitted[0].start_s == pytest.approx(0.0, abs=1e-3)
        assert emitted[0].end_s == pytest.approx(1.0, abs=1e-3)

        tail = buf.flush()
        assert len(tail) == 1
        assert tail[0].start_s == pytest.approx(6.0, abs=1e-3)

    def test_push_chunk_converts_stereo_48k_to_mono_16k(self) -> None:
        cfg = TranscriptionConfig(min_window_s=2.0, max_window_s=5.0, overlap_s=0.5)
        buf = SpeechWindowBuffer(cfg, speech_detector=_energy_detector)

        for i in range(5):
            chunk = _make_chunk(duration_s=0.2, timestamp_s=i * 0.2, sequence=i, amplitude=0.5)
            assert buf.push_chunk(chunk) == []

        windows = buf.flush()
        assert len(windows) == 1
        assert windows[0].sample_rate == 16000
        assert windows[0].audio.dtype == np.float32
        assert windows[0].audio.size == pytest.approx(16000, abs=16)

    def test_real_silero_vad_onnx_smoke_silence_returns_no_windows(self) -> None:
        """Smoke test using the real embedded Silero VAD ONNX model from faster-whisper."""
        cfg = TranscriptionConfig(min_window_s=2.0, max_window_s=5.0, overlap_s=0.5)
        buf = SpeechWindowBuffer(cfg)

        silence = np.zeros(16000 * 3, dtype=np.float32)
        assert buf.push_samples(silence, timestamp_s=0.0) == []
        assert buf.flush() == []

    @pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
    def test_push_samples_rejects_non_finite_values(self, bad_value: float) -> None:
        buf = SpeechWindowBuffer(TranscriptionConfig(), speech_detector=_energy_detector)
        samples = np.array([0.0, bad_value, 0.2], dtype=np.float32)
        with pytest.raises(ValueError, match="finite"):
            buf.push_samples(samples, timestamp_s=0.0)

    def test_push_chunk_rejects_non_16k_buffer_sample_rate(self) -> None:
        cfg = TranscriptionConfig(sample_rate=8000)
        buf = SpeechWindowBuffer(cfg, speech_detector=_energy_detector)
        chunk = _make_chunk(duration_s=0.2, timestamp_s=0.0, sequence=0, amplitude=0.5)
        with pytest.raises(ValueError, match="16000"):
            buf.push_chunk(chunk)

    def test_degenerate_overlapping_spans_fall_back_to_forced_cut(self) -> None:
        cfg = TranscriptionConfig(
            min_window_s=2.0,
            max_window_s=5.0,
            overlap_s=0.5,
            vad=VadConfig(speech_pad_ms=250, min_silence_duration_ms=500),
        )

        def overlapping_detector(
            audio: np.ndarray,
            vad_options: Any = None,
            *,
            sampling_rate: int = 16000,
        ) -> list[dict[str, int]]:
            # Two spans starting at 0 so next_speech_start == win_start == 0
            return [{"start": 0, "end": audio.size}, {"start": 0, "end": audio.size}]

        buf = SpeechWindowBuffer(cfg, speech_detector=overlapping_detector)
        windows = buf.push_samples(np.full(16000 * 5, 0.5, dtype=np.float32), timestamp_s=0.0)
        assert len(windows) == 1
        assert windows[0].is_forced_cut is True
        assert windows[0].duration_s == pytest.approx(5.0, abs=1e-3)
