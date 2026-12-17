"""Asynchronous streaming transcription pipeline with overlap boundary deduplication."""

from __future__ import annotations

import asyncio
import inspect
import string
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from typing import Any

from audio.models import AudioChunk
from transcription.buffer import SpeechWindowBuffer
from transcription.engine import WhisperTranscriber
from transcription.models import (
    AudioWindow,
    DeviceResolution,
    TranscribedSegment,
    TranscriptionConfig,
)

SegmentCallback = Callable[[TranscribedSegment], Any]

_EDGE_PUNCTUATION = string.punctuation + "«»“”‘’…—–¡¿"
_OVERLAP_TIME_TOLERANCE_S = 0.05
_OVERLAP_BOUNDARY_SLACK_S = 0.15


def _normalize_word(word: str) -> str:
    return word.strip(_EDGE_PUNCTUATION).lower()


def _strip_overlapping_prefix(previous_text: str, current_text: str) -> str:
    """Remove leading words in ``current_text`` that duplicate a suffix of ``previous_text``."""
    prev_words = previous_text.split()
    curr_words = current_text.split()
    if not prev_words or not curr_words:
        return current_text

    prev_norm = [_normalize_word(word) for word in prev_words]
    curr_norm = [_normalize_word(word) for word in curr_words]

    max_k = min(len(prev_norm), len(curr_norm))
    for k in range(max_k, 0, -1):
        suffix = prev_norm[-k:]
        prefix = curr_norm[:k]
        if any(not token for token in suffix):
            continue
        if suffix == prefix:
            return " ".join(curr_words[k:]).strip()

    return current_text


class StreamingTranscriber:
    """Streaming pipeline connecting ``SpeechWindowBuffer`` and ``WhisperTranscriber``."""

    def __init__(
        self,
        config: TranscriptionConfig | None = None,
        *,
        buffer: SpeechWindowBuffer | None = None,
        transcriber: WhisperTranscriber | None = None,
        on_segment: SegmentCallback | None = None,
    ) -> None:
        self._config = config or (
            transcriber.config
            if transcriber is not None
            else buffer.config
            if buffer is not None
            else TranscriptionConfig()
        )
        self._buffer = buffer or SpeechWindowBuffer(self._config)
        self._transcriber = transcriber or WhisperTranscriber(self._config)
        self._on_segment = on_segment

        self._lock = asyncio.Lock()
        self._next_sequence: int = 0
        self._last_emitted_end_s: float = 0.0
        self._last_emitted_text: str = ""

    @property
    def config(self) -> TranscriptionConfig:
        """Return the active transcription configuration."""
        return self._config

    @property
    def buffer(self) -> SpeechWindowBuffer:
        """Return the underlying VAD window buffer."""
        return self._buffer

    @property
    def transcriber(self) -> WhisperTranscriber:
        """Return the underlying Whisper transcription engine."""
        return self._transcriber

    @property
    def device_resolution(self) -> DeviceResolution | None:
        """Return the resolved execution device once the model is loaded."""
        return self._transcriber.device_resolution

    def reset(self) -> None:
        """Reset streaming buffer, sequence counter and overlap tracking state.

        Must not be called concurrently with ``process_chunk()`` or ``flush()``.
        """
        self._buffer.reset()
        self._next_sequence = 0
        self._last_emitted_end_s = 0.0
        self._last_emitted_text = ""

    async def load(self) -> DeviceResolution:
        """Preload the underlying Whisper model in a worker thread."""
        async with self._lock:
            return await asyncio.to_thread(self._transcriber.load)

    async def process_chunk(self, chunk: AudioChunk) -> list[TranscribedSegment]:
        """Feed one ``AudioChunk`` into the VAD buffer and transcribe any ready windows."""
        async with self._lock:
            windows = await asyncio.to_thread(self._buffer.push_chunk, chunk)
            return await self._transcribe_windows(windows)

    async def flush(self) -> list[TranscribedSegment]:
        """Flush any buffered speech at end-of-stream and transcribe remaining windows."""
        async with self._lock:
            windows = await asyncio.to_thread(self._buffer.flush)
            return await self._transcribe_windows(windows)

    async def transcribe_stream(
        self,
        chunks: AsyncIterator[AudioChunk],
    ) -> AsyncIterator[TranscribedSegment]:
        """Consume an async stream of ``AudioChunk`` items and yield ``TranscribedSegment``s."""
        async for chunk in chunks:
            segments = await self.process_chunk(chunk)
            for segment in segments:
                yield segment

        for segment in await self.flush():
            yield segment

    async def _transcribe_windows(
        self,
        windows: list[AudioWindow],
    ) -> list[TranscribedSegment]:
        emitted: list[TranscribedSegment] = []
        for window in windows:
            if (
                window.overlap_prefix_s == 0.0
                and window.start_s + _OVERLAP_TIME_TOLERANCE_S < self._last_emitted_end_s
            ):
                self._last_emitted_end_s = 0.0
                self._last_emitted_text = ""

            raw_segments = await asyncio.to_thread(
                self._transcriber.transcribe_window,
                window,
                starting_sequence=self._next_sequence,
            )
            deduped = self._deduplicate_window_segments(window, raw_segments)
            for segment in deduped:
                numbered = replace(segment, sequence=self._next_sequence)
                self._next_sequence += 1
                self._last_emitted_end_s = max(self._last_emitted_end_s, numbered.t_fim)
                self._last_emitted_text = numbered.text
                emitted.append(numbered)
                await self._invoke_callback(numbered)
        return emitted

    def _deduplicate_window_segments(
        self,
        window: AudioWindow,
        segments: list[TranscribedSegment],
    ) -> list[TranscribedSegment]:
        if window.overlap_prefix_s <= 0.0 or not segments:
            return segments

        overlap_boundary_s = window.start_s + window.overlap_prefix_s
        kept: list[TranscribedSegment] = []
        checked_text_boundary = False

        for segment in segments:
            if (
                self._last_emitted_end_s > 0.0
                and segment.t_fim <= self._last_emitted_end_s + _OVERLAP_TIME_TOLERANCE_S
            ):
                continue

            if (
                not checked_text_boundary
                and self._last_emitted_text
                and segment.t_ini <= overlap_boundary_s + _OVERLAP_BOUNDARY_SLACK_S
            ):
                checked_text_boundary = True
                cleaned_text = _strip_overlapping_prefix(self._last_emitted_text, segment.text)
                if not cleaned_text:
                    continue
                if cleaned_text != segment.text:
                    cut_s = max(overlap_boundary_s, self._last_emitted_end_s)
                    if segment.t_ini < cut_s < segment.t_fim:
                        offset = int(round((cut_s - segment.t_ini) * segment.sample_rate))
                        if segment.audio.size > 0:
                            clamped_offset = max(0, min(offset, segment.audio.size - 1))
                            trimmed_audio = segment.audio[clamped_offset:].copy()
                        else:
                            trimmed_audio = segment.audio
                        segment = replace(
                            segment,
                            text=cleaned_text,
                            t_ini=cut_s,
                            audio=trimmed_audio,
                        )
                    else:
                        segment = replace(segment, text=cleaned_text)

            kept.append(segment)

        return kept

    async def _invoke_callback(self, segment: TranscribedSegment) -> None:
        if self._on_segment is None:
            return
        result = self._on_segment(segment)
        if inspect.isawaitable(result):
            await result
