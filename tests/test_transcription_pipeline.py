"""Unit tests for StreamingTranscriber, overlap deduplication, cancellation and benchmark CLI."""

from __future__ import annotations

import asyncio
import json
import wave
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from audio.models import AudioChunk
from transcription.benchmark import (
    format_json_report,
    format_markdown_report,
    load_wav_mono_16k,
    run_benchmark,
)
from transcription.benchmark import main as benchmark_main
from transcription.buffer import SpeechWindowBuffer
from transcription.engine import WhisperTranscriber
from transcription.models import TranscriptionConfig
from transcription.pipeline import StreamingTranscriber, _strip_overlapping_prefix


@dataclass
class _FakeRawSegment:
    start: float
    end: float
    text: str
    avg_logprob: float = -0.1
    no_speech_prob: float = 0.01


@dataclass
class _FakeInfo:
    language: str = "pt"


class _ScriptedModel:
    def __init__(self, script: list[list[_FakeRawSegment]]) -> None:
        self._script = list(script)
        self.call_count = 0

    def transcribe(self, audio: np.ndarray, **kwargs: Any) -> tuple[Any, _FakeInfo]:
        idx = self.call_count
        self.call_count += 1
        segs = self._script[idx] if idx < len(self._script) else []
        return iter(segs), _FakeInfo()


def _make_speech_chunk(timestamp_s: float, sequence: int, active: bool = True) -> AudioChunk:
    n_frames = 9600  # 200ms @ 48kHz
    val = 16000 if active else 0
    pcm = np.full((n_frames, 2), val, dtype=np.int16).tobytes()
    return AudioChunk(
        pcm_s16le=pcm,
        sample_rate=48000,
        channels=2,
        sample_width=2,
        sequence=sequence,
        timestamp_s=timestamp_s,
        duration_s=0.2,
        sink_name="sink-test",
    )


def _always_speech_detector(
    audio: np.ndarray,
    vad_options: Any = None,
    *,
    sampling_rate: int = 16000,
) -> list[dict[str, int]]:
    if float(np.max(np.abs(audio))) < 0.05:
        return []
    return [{"start": 0, "end": audio.size}]


class TestOverlapDeduplicationHelper:
    def test_strips_case_and_punctuation_insensitive_prefix(self) -> None:
        assert (
            _strip_overlapping_prefix(
                "Hoje vamos revisar o plano de entrega.",
                "De entrega, para o próximo trimestre!",
            )
            == "para o próximo trimestre!"
        )

    def test_returns_empty_when_fully_duplicated(self) -> None:
        assert _strip_overlapping_prefix("plano de entrega", "Plano de entrega.") == ""

    def test_keeps_unrelated_text_unchanged(self) -> None:
        assert _strip_overlapping_prefix("bom dia", "tudo certo") == "tudo certo"


class TestStreamingTranscriber:
    def test_streaming_pipeline_deduplicates_overlap_and_invokes_callbacks(self) -> None:
        cfg = TranscriptionConfig(
            device="cpu",
            model_name="small",
            compute_type="int8",
            min_window_s=2.0,
            max_window_s=5.0,
            overlap_s=0.5,
        )
        # Window 1 (0..5s forced cut), Window 2 (4.5..6.0s final with 0.5s overlap)
        model = _ScriptedModel(
            [
                [_FakeRawSegment(start=0.0, end=5.0, text="Hoje vamos revisar o plano de entrega")],
                [
                    # Fully inside overlap (4.5 + 0.0 -> 4.5 + 0.4 = 4.9 <= 5.05): discarded
                    _FakeRawSegment(start=0.0, end=0.4, text="de entrega"),
                    # Crosses boundary with repeated words: stripped
                    _FakeRawSegment(start=0.2, end=1.5, text="de entrega para o cliente"),
                ],
            ]
        )
        buf = SpeechWindowBuffer(cfg, speech_detector=_always_speech_detector)
        engine = WhisperTranscriber(cfg, model_factory=lambda *a, **kw: model)

        callback_seen: list[str] = []

        async def on_seg(seg: Any) -> None:
            callback_seen.append(seg.text)

        pipeline = StreamingTranscriber(
            cfg,
            buffer=buf,
            transcriber=engine,
            on_segment=on_seg,
        )

        async def _chunks() -> AsyncIterator[AudioChunk]:
            for i in range(30):  # 6.0 s of continuous speech
                yield _make_speech_chunk(timestamp_s=i * 0.2, sequence=i, active=True)

        async def _run() -> list[Any]:
            return [seg async for seg in pipeline.transcribe_stream(_chunks())]

        segments = asyncio.run(_run())
        assert [s.sequence for s in segments] == [0, 1]
        assert segments[0].text == "Hoje vamos revisar o plano de entrega"
        assert segments[1].text == "para o cliente"
        assert segments[1].t_ini >= segments[0].t_fim
        assert segments[1].t_ini == pytest.approx(5.0, abs=1e-3)
        assert segments[1].t_fim == pytest.approx(6.0, abs=1e-3)
        assert segments[1].audio.size > 0
        assert segments[1].audio.size == pytest.approx(
            segments[1].duration_s * segments[1].sample_rate,
            abs=16,
        )
        assert callback_seen == [
            "Hoje vamos revisar o plano de entrega",
            "para o cliente",
        ]

    def test_backward_timestamp_jump_resets_temporal_state_before_overlap(self) -> None:
        cfg = TranscriptionConfig(
            device="cpu",
            model_name="small",
            compute_type="int8",
            min_window_s=2.0,
            max_window_s=5.0,
            overlap_s=0.5,
        )
        # Window 1 (100.0..101.0 flushed on backward jump to 0.0)
        # Window 2 (0.0..5.0 forced cut)
        # Window 3 (4.5..6.0 final with 0.5s overlap)
        model = _ScriptedModel(
            [
                [_FakeRawSegment(start=0.0, end=1.0, text="Fala anterior")],
                [_FakeRawSegment(start=0.0, end=5.0, text="Nova sessão iniciada agora")],
                [_FakeRawSegment(start=0.2, end=1.5, text="iniciada agora com sucesso")],
            ]
        )
        buf = SpeechWindowBuffer(cfg, speech_detector=_always_speech_detector)
        engine = WhisperTranscriber(cfg, model_factory=lambda *a, **kw: model)
        pipeline = StreamingTranscriber(cfg, buffer=buf, transcriber=engine)

        async def _chunks() -> AsyncIterator[AudioChunk]:
            # 1.0 s at timestamp 100.0 s
            for i in range(5):
                yield _make_speech_chunk(timestamp_s=100.0 + i * 0.2, sequence=i, active=True)
            # Backward jump to 0.0 s with 6.0 s continuous speech (triggers forced cut + overlap)
            for i in range(30):
                yield _make_speech_chunk(timestamp_s=i * 0.2, sequence=5 + i, active=True)

        async def _run() -> list[Any]:
            return [seg async for seg in pipeline.transcribe_stream(_chunks())]

        segments = asyncio.run(_run())
        assert [s.sequence for s in segments] == [0, 1, 2]
        assert segments[0].text == "Fala anterior"
        assert segments[1].text == "Nova sessão iniciada agora"
        assert segments[2].text == "com sucesso"
        assert segments[2].t_ini >= segments[1].t_fim

    def test_cancellation_propagates_cleanly_without_flushing(self) -> None:
        cfg = TranscriptionConfig(device="cpu", model_name="small", compute_type="int8")
        model = _ScriptedModel([[_FakeRawSegment(start=0.0, end=1.0, text="should not flush")]])
        buf = SpeechWindowBuffer(cfg, speech_detector=_always_speech_detector)
        engine = WhisperTranscriber(cfg, model_factory=lambda *a, **kw: model)
        pipeline = StreamingTranscriber(cfg, buffer=buf, transcriber=engine)

        async def _slow_chunks() -> AsyncIterator[AudioChunk]:
            yield _make_speech_chunk(timestamp_s=0.0, sequence=0, active=True)
            await asyncio.sleep(10)

        async def _run() -> None:
            task = asyncio.create_task(_consume(pipeline, _slow_chunks()))
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_run())
        assert model.call_count == 0


async def _consume(
    pipeline: StreamingTranscriber,
    chunks: AsyncIterator[AudioChunk],
) -> list[Any]:
    return [seg async for seg in pipeline.transcribe_stream(chunks)]


class TestBenchmarkModule:
    def _write_test_wav(self, path: Path, *, sample_rate: int = 48000, channels: int = 2) -> None:
        n_frames = sample_rate * 2  # 2 seconds
        t = np.arange(n_frames, dtype=np.float32) / sample_rate
        tone = (np.sin(2.0 * np.pi * 220.0 * t) * 0.3 * 32767.0).astype(np.int16)
        interleaved = np.repeat(tone[:, None], channels, axis=1)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(interleaved.tobytes())

    def test_load_wav_mono_16k_converts_stereo_48k(self, tmp_path: Path) -> None:
        wav_path = tmp_path / "sample.wav"
        self._write_test_wav(wav_path, sample_rate=48000, channels=2)

        samples, sr = load_wav_mono_16k(wav_path)
        assert sr == 16000
        assert samples.ndim == 1
        assert samples.dtype == np.float32
        assert samples.size == pytest.approx(32000, abs=16)

    def test_run_benchmark_and_formatters(self, tmp_path: Path) -> None:
        wav_path = tmp_path / "sample.wav"
        self._write_test_wav(wav_path, sample_rate=16000, channels=1)

        model = _ScriptedModel(
            [
                [_FakeRawSegment(start=0.0, end=2.0, text="Teste de benchmark.")],
                [_FakeRawSegment(start=0.0, end=2.0, text="Teste de benchmark.")],
            ]
        )
        cfg = TranscriptionConfig(device="cpu", model_name="small", compute_type="int8")
        report = run_benchmark(
            wav_path,
            config=cfg,
            runs=2,
            model_factory=lambda *a, **kw: model,
        )

        assert report.audio_duration_s == pytest.approx(2.0, abs=0.01)
        assert len(report.runs) == 2
        assert report.cold_run.is_cold is True
        assert report.warm_runs[0].is_cold is False
        assert report.warm_mean_rtf is not None

        md = format_markdown_report(report)
        assert "Benchmark RTF" in md
        assert "Teste de benchmark." in md

        parsed = json.loads(format_json_report(report))
        assert parsed["device_resolution"]["active_device"] == "cpu"
        assert len(parsed["runs"]) == 2

    def test_benchmark_cli_missing_file_returns_nonzero(self, tmp_path: Path) -> None:
        exit_code = benchmark_main([str(tmp_path / "missing.wav"), "--device", "cpu"])
        assert exit_code == 1

    def test_benchmark_cli_invalid_config_returns_one_cleanly(self, tmp_path: Path) -> None:
        wav_path = tmp_path / "sample.wav"
        self._write_test_wav(wav_path, sample_rate=16000, channels=1)
        exit_code = benchmark_main([str(wav_path), "--device", "cpu", "--beam-size", "0"])
        assert exit_code == 1
