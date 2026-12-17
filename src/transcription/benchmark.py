"""CLI and helpers to benchmark faster-whisper Real-Time Factor (RTF) locally."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import wave
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from audio.processing import (
    PCM_S16_SAMPLE_WIDTH,
    TARGET_SAMPLE_RATE,
    downmix_to_mono,
    pcm_s16le_to_mono_16k,
    resample_mono,
)
from config import DEVICE_DEFAULTS, DeviceType
from preflight import probe_cuda_runtime
from transcription.engine import ModelFactory, WhisperTranscriber
from transcription.models import (
    AudioWindow,
    DeviceResolution,
    TranscriptionConfig,
)


@dataclass(frozen=True)
class BenchmarkRunResult:
    """Timing and output metrics for a single transcription pass."""

    run_index: int
    is_cold: bool
    inference_time_s: float
    rtf: float
    segment_count: int
    transcript: str


@dataclass(frozen=True)
class BenchmarkReport:
    """Structured RTF benchmark report for a single model/device configuration."""

    audio_path: str
    audio_duration_s: float
    sample_rate: int
    language: str | None
    vad_filter: bool
    beam_size: int
    model_load_time_s: float
    device_resolution: DeviceResolution
    gpu_name: str | None
    cpu_count: int
    platform_info: str
    runs: tuple[BenchmarkRunResult, ...]

    @property
    def cold_run(self) -> BenchmarkRunResult:
        return self.runs[0]

    @property
    def warm_runs(self) -> tuple[BenchmarkRunResult, ...]:
        return self.runs[1:]

    @property
    def warm_mean_inference_time_s(self) -> float | None:
        if not self.warm_runs:
            return None
        return sum(r.inference_time_s for r in self.warm_runs) / len(self.warm_runs)

    @property
    def warm_mean_rtf(self) -> float | None:
        if not self.warm_runs:
            return None
        return sum(r.rtf for r in self.warm_runs) / len(self.warm_runs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a JSON-compatible dictionary."""
        return {
            "audio_path": self.audio_path,
            "audio_duration_s": round(self.audio_duration_s, 4),
            "sample_rate": self.sample_rate,
            "language": self.language,
            "vad_filter": self.vad_filter,
            "beam_size": self.beam_size,
            "model_load_time_s": round(self.model_load_time_s, 4),
            "device_resolution": asdict(self.device_resolution),
            "gpu_name": self.gpu_name,
            "cpu_count": self.cpu_count,
            "platform_info": self.platform_info,
            "cold_inference_time_s": round(self.cold_run.inference_time_s, 4),
            "cold_rtf": round(self.cold_run.rtf, 4),
            "warm_mean_inference_time_s": (
                round(self.warm_mean_inference_time_s, 4)
                if self.warm_mean_inference_time_s is not None
                else None
            ),
            "warm_mean_rtf": (
                round(self.warm_mean_rtf, 4) if self.warm_mean_rtf is not None else None
            ),
            "runs": [
                {
                    "run_index": r.run_index,
                    "is_cold": r.is_cold,
                    "inference_time_s": round(r.inference_time_s, 4),
                    "rtf": round(r.rtf, 4),
                    "segment_count": r.segment_count,
                    "transcript": r.transcript,
                }
                for r in self.runs
            ],
        }


def load_wav_mono_16k(
    path: Path | str,
    *,
    target_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """Load a WAV file and convert it to 1D float32 mono audio at ``target_rate`` Hz."""
    wav_path = Path(path)
    if not wav_path.is_file():
        raise FileNotFoundError(f"WAV file not found: {wav_path}")

    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if sample_width == PCM_S16_SAMPLE_WIDTH:
        mono_16k = pcm_s16le_to_mono_16k(
            raw_bytes,
            sample_rate=sample_rate,
            channels=channels,
            target_rate=target_rate,
        )
        return mono_16k, target_rate

    if sample_width == 4:
        samples = np.frombuffer(raw_bytes, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sample_width == 1:
        samples = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(
            f"Unsupported WAV sample width ({sample_width} bytes). Expected 1, 2 (s16le) or 4."
        )

    mono = downmix_to_mono(samples.reshape(-1, channels))
    mono_16k = resample_mono(mono, source_rate=sample_rate, target_rate=target_rate)
    return mono_16k, target_rate


def _detect_gpu_name(active_device: DeviceType) -> str | None:
    if active_device != "cuda":
        return None
    try:
        probe = probe_cuda_runtime()
        return probe.torch_device_name
    except Exception:
        return None


def run_benchmark(
    audio_path: Path | str,
    *,
    config: TranscriptionConfig | None = None,
    runs: int = 2,
    transcriber: WhisperTranscriber | None = None,
    model_factory: ModelFactory | None = None,
) -> BenchmarkReport:
    """Run one or more transcription passes over ``audio_path`` and return a ``BenchmarkReport``."""
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")

    resolved_config = config or (
        transcriber.config if transcriber is not None else TranscriptionConfig()
    )
    samples, sample_rate = load_wav_mono_16k(audio_path, target_rate=resolved_config.sample_rate)
    audio_duration_s = samples.size / sample_rate
    if audio_duration_s <= 0:
        raise ValueError(f"Input WAV contains no audio frames: {audio_path}")

    engine = transcriber or WhisperTranscriber(
        resolved_config,
        model_factory=model_factory,
    )
    resolution = engine.load()
    load_time_s = engine.model_load_time_s or 0.0

    window = AudioWindow(
        audio=samples,
        sample_rate=sample_rate,
        start_s=0.0,
        end_s=audio_duration_s,
    )

    run_results: list[BenchmarkRunResult] = []
    for idx in range(runs):
        t0 = time.perf_counter()
        segments = engine.transcribe_window(window, starting_sequence=0)
        inference_time_s = max(0.0, time.perf_counter() - t0)
        rtf = inference_time_s / audio_duration_s
        transcript = " ".join(seg.text for seg in segments).strip()
        run_results.append(
            BenchmarkRunResult(
                run_index=idx + 1,
                is_cold=(idx == 0),
                inference_time_s=inference_time_s,
                rtf=rtf,
                segment_count=len(segments),
                transcript=transcript,
            )
        )

    return BenchmarkReport(
        audio_path=str(audio_path),
        audio_duration_s=audio_duration_s,
        sample_rate=sample_rate,
        language=resolved_config.language,
        vad_filter=resolved_config.vad_filter,
        beam_size=resolved_config.beam_size,
        model_load_time_s=load_time_s,
        device_resolution=resolution,
        gpu_name=_detect_gpu_name(resolution.active_device),
        cpu_count=os.cpu_count() or 1,
        platform_info=f"{platform.system()} {platform.release()} ({platform.machine()})",
        runs=tuple(run_results),
    )


def format_json_report(report: BenchmarkReport) -> str:
    """Format a ``BenchmarkReport`` as indented JSON."""
    return json.dumps(report.to_dict(), ensure_ascii=False, indent=2)


def format_markdown_report(report: BenchmarkReport) -> str:
    """Format a ``BenchmarkReport`` as a concise Markdown summary with run table."""
    res = report.device_resolution
    device_label = res.active_device
    if report.gpu_name:
        device_label = f"{res.active_device} ({report.gpu_name})"
    if res.fell_back_to_cpu:
        device_label = f"{device_label} [fallback from cuda]"

    lines = [
        f"### Benchmark RTF — `{res.model_name}` (`{res.compute_type}` / `{device_label}`)",
        "",
        (
            f"- **Áudio:** `{report.audio_path}` "
            f"({report.audio_duration_s:.2f} s @ {report.sample_rate} Hz)"
        ),
        (
            f"- **Idioma / VAD / Beam:** `{report.language or 'auto'}` / "
            f"`vad_filter={report.vad_filter}` / `beam_size={report.beam_size}`"
        ),
        f"- **Tempo de carga do modelo:** `{report.model_load_time_s:.3f} s`",
        f"- **CPUs / Plataforma:** `{report.cpu_count}` CPUs — `{report.platform_info}`",
        "",
        "| Execução | Tipo | Inferência (s) | RTF | Segmentos |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for run in report.runs:
        kind = "cold" if run.is_cold else "warm"
        lines.append(
            f"| {run.run_index} | {kind} | {run.inference_time_s:.3f} "
            f"| {run.rtf:.4f} | {run.segment_count} |"
        )

    if report.warm_mean_rtf is not None and report.warm_mean_inference_time_s is not None:
        lines.append("")
        lines.append(
            f"- **Média warm:** `{report.warm_mean_inference_time_s:.3f} s` "
            f"(**RTF `{report.warm_mean_rtf:.4f}`**)"
        )

    preview = report.runs[-1].transcript
    if preview:
        lines.append(f"- **Transcrição:** {preview}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the RTF benchmark module."""
    parser = argparse.ArgumentParser(
        prog="python -m transcription.benchmark",
        description="Benchmark local faster-whisper Real-Time Factor (RTF) on GPU or CPU.",
    )
    parser.add_argument("audio", type=Path, help="Path to input WAV file.")
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Execution device (default: cuda).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Whisper model name/path (default: large-v3 on cuda, small on cpu).",
    )
    parser.add_argument(
        "--compute-type",
        default=None,
        help="CTranslate2 compute_type (default: float16 on cuda, int8 on cpu).",
    )
    parser.add_argument(
        "--language",
        default="pt",
        help="Language code or 'auto' for auto-detection (default: pt).",
    )
    parser.add_argument(
        "--no-vad-filter",
        action="store_true",
        help="Disable Silero VAD filter inside faster-whisper.",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="Beam size for decoding (default: 5).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=2,
        help="Total number of passes including cold pass (default: 2).",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=0,
        help="Number of CPU threads for CTranslate2 (0 = auto).",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Fail instead of falling back to CPU when CUDA is unavailable.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the rendered report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m transcription.benchmark``."""
    parser = build_parser()
    args = parser.parse_args(argv)

    device: DeviceType = args.device
    default_model, default_compute = DEVICE_DEFAULTS[device]
    language = None if str(args.language).strip().lower() == "auto" else args.language

    try:
        config = TranscriptionConfig(
            device=device,
            model_name=args.model or default_model,
            compute_type=args.compute_type or default_compute,
            auto_fallback_to_cpu=not args.no_fallback,
            language=language,
            vad_filter=not args.no_vad_filter,
            beam_size=args.beam_size,
            cpu_threads=args.cpu_threads,
        )
        report = run_benchmark(args.audio, config=config, runs=args.runs)
    except Exception as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 1

    rendered = (
        format_json_report(report) if args.format == "json" else format_markdown_report(report)
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
