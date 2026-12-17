"""Silero VAD-guided rolling audio window buffer with overlap and discontinuity handling."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from audio.models import AudioChunk
from audio.processing import TARGET_SAMPLE_RATE
from transcription.models import AudioWindow, TranscriptionConfig

SpeechDetector = Callable[..., list[dict[str, int]]]

DISCONTINUITY_TOLERANCE_S = 0.05


def _default_speech_detector(
    audio: np.ndarray,
    vad_options: Any = None,
    *,
    sampling_rate: int = 16000,
) -> list[dict[str, int]]:
    from faster_whisper.vad import get_speech_timestamps

    return get_speech_timestamps(audio, vad_options=vad_options, sampling_rate=sampling_rate)


class SpeechWindowBuffer:
    """Accumulates 16 kHz mono audio chunks and emits 2-5 s speech windows guided by Silero VAD."""

    def __init__(
        self,
        config: TranscriptionConfig | None = None,
        *,
        speech_detector: SpeechDetector | None = None,
    ) -> None:
        self._config = config or TranscriptionConfig()
        self._speech_detector = speech_detector or _default_speech_detector
        self._vad_options = self._config.vad.to_vad_options()

        sr = self._config.sample_rate
        self._sample_rate = sr
        self._min_window_samples = int(round(self._config.min_window_s * sr))
        self._max_window_samples = int(round(self._config.max_window_s * sr))
        self._overlap_samples = int(round(self._config.overlap_s * sr))
        self._min_silence_samples = int(
            round((self._config.vad.min_silence_duration_ms / 1000.0) * sr)
        )
        self._speech_pad_samples = int(round((self._config.vad.speech_pad_ms / 1000.0) * sr))

        self._buffer = np.empty((0,), dtype=np.float32)
        self._buffer_start_s: float | None = None
        self._next_overlap_prefix_s: float = 0.0

    @property
    def config(self) -> TranscriptionConfig:
        """Return the active transcription configuration."""
        return self._config

    @property
    def buffered_duration_s(self) -> float:
        """Current buffered audio duration in seconds."""
        return self._buffer.size / self._sample_rate

    def reset(self) -> None:
        """Clear all buffered audio and timestamp state."""
        self._buffer = np.empty((0,), dtype=np.float32)
        self._buffer_start_s = None
        self._next_overlap_prefix_s = 0.0

    def push_chunk(self, chunk: AudioChunk) -> list[AudioWindow]:
        """Convert an ``AudioChunk`` to 16 kHz mono float32 and feed it into the buffer."""
        if self._sample_rate != TARGET_SAMPLE_RATE:
            raise ValueError(
                f"SpeechWindowBuffer.push_chunk requires sample_rate={TARGET_SAMPLE_RATE}, "
                f"got {self._sample_rate}"
            )
        samples = chunk.to_mono_16k()
        return self.push_samples(samples, timestamp_s=chunk.timestamp_s)

    def push_samples(self, samples: np.ndarray, *, timestamp_s: float) -> list[AudioWindow]:
        """Append 1D float32 mono samples at ``timestamp_s`` and emit any ready windows."""
        if (
            isinstance(timestamp_s, bool)
            or not isinstance(timestamp_s, (int, float))
            or math.isnan(timestamp_s)
            or math.isinf(timestamp_s)
            or timestamp_s < 0
        ):
            raise ValueError(f"timestamp_s must be finite and non-negative, got {timestamp_s!r}")

        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D mono audio array, got {arr.ndim}D")
        if arr.size == 0:
            return []
        if not np.isfinite(arr).all():
            raise ValueError("Audio samples must contain only finite values (no NaN or Inf)")

        emitted: list[AudioWindow] = []
        if self._buffer_start_s is not None and self._buffer.size > 0:
            expected_s = self._buffer_start_s + (self._buffer.size / self._sample_rate)
            if abs(float(timestamp_s) - expected_s) > DISCONTINUITY_TOLERANCE_S:
                emitted.extend(self.flush())

        if self._buffer_start_s is None:
            self._buffer_start_s = float(timestamp_s)
            self._buffer = arr.copy()
            self._next_overlap_prefix_s = 0.0
        else:
            self._buffer = np.concatenate((self._buffer, arr))

        emitted.extend(self._drain_ready_windows())
        return emitted

    def flush(self) -> list[AudioWindow]:
        """Emit any remaining buffered speech at end-of-stream and reset the buffer."""
        if self._buffer.size == 0 or self._buffer_start_s is None:
            self.reset()
            return []

        spans = self._detect_speech(self._buffer)
        if not spans:
            self.reset()
            return []

        first_start = spans[0]["start"]
        last_end = spans[-1]["end"]
        win_start = max(0, first_start - self._speech_pad_samples)
        win_end = min(self._buffer.size, last_end + self._speech_pad_samples)

        window = self._build_window(
            win_start=win_start,
            win_end=win_end,
            is_forced_cut=False,
            is_final=True,
        )
        self.reset()
        return [window]

    def _detect_speech(self, audio: np.ndarray) -> list[dict[str, int]]:
        raw_spans = self._speech_detector(
            audio,
            self._vad_options,
            sampling_rate=self._sample_rate,
        )
        length = audio.size
        cleaned: list[dict[str, int]] = []
        for span in raw_spans:
            start = max(0, min(int(span["start"]), length))
            end = max(0, min(int(span["end"]), length))
            if end > start:
                cleaned.append({"start": start, "end": end})
        cleaned.sort(key=lambda item: (item["start"], item["end"]))
        return cleaned

    def _effective_overlap_s(self, win_start: int, win_end: int) -> float:
        if self._next_overlap_prefix_s <= 0.0:
            return 0.0
        retained_end_samples = int(round(self._next_overlap_prefix_s * self._sample_rate))
        overlap_samples = max(0, min(retained_end_samples, win_end) - win_start)
        return overlap_samples / self._sample_rate

    def _build_window(
        self,
        *,
        win_start: int,
        win_end: int,
        is_forced_cut: bool,
        is_final: bool,
    ) -> AudioWindow:
        assert self._buffer_start_s is not None
        start_s = self._buffer_start_s + (win_start / self._sample_rate)
        end_s = self._buffer_start_s + (win_end / self._sample_rate)
        overlap_prefix_s = self._effective_overlap_s(win_start, win_end)
        return AudioWindow(
            audio=self._buffer[win_start:win_end].copy(),
            sample_rate=self._sample_rate,
            start_s=start_s,
            end_s=end_s,
            overlap_prefix_s=overlap_prefix_s,
            is_forced_cut=is_forced_cut,
            is_final=is_final,
        )

    def _advance_buffer(self, consume_samples: int, *, next_overlap_prefix_s: float = 0.0) -> None:
        assert self._buffer_start_s is not None
        if consume_samples >= self._buffer.size:
            self._buffer = np.empty((0,), dtype=np.float32)
            self._buffer_start_s = None
            self._next_overlap_prefix_s = 0.0
            return
        self._buffer = self._buffer[consume_samples:].copy()
        self._buffer_start_s += consume_samples / self._sample_rate
        self._next_overlap_prefix_s = next_overlap_prefix_s

    def _drain_ready_windows(self) -> list[AudioWindow]:
        emitted: list[AudioWindow] = []

        while self._buffer.size >= self._min_window_samples:
            assert self._buffer_start_s is not None
            inspect_len = min(self._buffer.size, self._max_window_samples)
            spans = self._detect_speech(self._buffer[:inspect_len])

            if not spans:
                keep = min(inspect_len, self._speech_pad_samples)
                discard = inspect_len - keep
                if discard <= 0:
                    break
                self._advance_buffer(discard, next_overlap_prefix_s=0.0)
                continue

            last_end = spans[-1]["end"]
            trailing_silence = inspect_len - last_end

            if trailing_silence >= self._min_silence_samples:
                first_start = spans[0]["start"]
                win_start = max(0, first_start - self._speech_pad_samples)
                win_end = min(inspect_len, last_end + self._speech_pad_samples)
                emitted.append(
                    self._build_window(
                        win_start=win_start,
                        win_end=win_end,
                        is_forced_cut=False,
                        is_final=False,
                    )
                )
                self._advance_buffer(win_end, next_overlap_prefix_s=0.0)
                continue

            if self._buffer.size >= self._max_window_samples:
                first_start = spans[0]["start"]
                win_start = max(0, first_start - self._speech_pad_samples)

                if len(spans) >= 2:
                    prev_end = spans[-2]["end"]
                    next_speech_start = spans[-1]["start"]
                    win_end = min(next_speech_start, prev_end + self._speech_pad_samples)
                    if win_end > win_start:
                        emitted.append(
                            self._build_window(
                                win_start=win_start,
                                win_end=win_end,
                                is_forced_cut=False,
                                is_final=False,
                            )
                        )
                        self._advance_buffer(win_end, next_overlap_prefix_s=0.0)
                        continue

                cut_end = self._max_window_samples
                emitted.append(
                    self._build_window(
                        win_start=win_start,
                        win_end=cut_end,
                        is_forced_cut=True,
                        is_final=False,
                    )
                )
                retain_from = max(win_start, cut_end - self._overlap_samples)
                if retain_from <= 0:
                    retain_from = cut_end
                    retained_s = 0.0
                else:
                    retained_s = (cut_end - retain_from) / self._sample_rate
                self._advance_buffer(retain_from, next_overlap_prefix_s=retained_s)
                continue

            break

        return emitted
