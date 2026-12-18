"""Incremental WAV stream writer backed by the Python stdlib wave module."""

from __future__ import annotations

import threading
import wave
from collections import deque
from pathlib import Path
from types import TracebackType
from typing import Literal

from audio.processing import mix_pcm_s16le


class WavStreamWriter:
    """Write raw interleaved PCM frames incrementally to a WAV file."""

    def __init__(
        self,
        path: Path | str,
        *,
        sample_rate: int = 48000,
        channels: int = 2,
        sample_width: int = 2,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")
        if sample_width <= 0:
            raise ValueError(f"sample_width must be positive, got {sample_width}")

        self.path = Path(path)
        self.sample_rate = sample_rate
        self.channels = channels
        self.sample_width = sample_width
        self._frame_size = channels * sample_width
        self._bytes_written = 0
        self._closed = False
        self._lock = threading.Lock()

        self.path.parent.mkdir(parents=True, exist_ok=True)
        wav = wave.open(str(self.path), "wb")
        try:
            wav.setnchannels(channels)
            wav.setsampwidth(sample_width)
            wav.setframerate(sample_rate)
        except Exception:
            wav.close()
            raise
        self._wav: wave.Wave_write | None = wav

    @property
    def bytes_written(self) -> int:
        """Total PCM payload bytes written so far."""
        return self._bytes_written

    @property
    def frames_written(self) -> int:
        """Total PCM audio frames written so far."""
        return self._bytes_written // self._frame_size

    @property
    def is_closed(self) -> bool:
        """Return True once the WAV file has been finalized and closed."""
        return self._closed

    def write(self, pcm_bytes: bytes) -> int:
        """Append frame-aligned PCM bytes to the WAV file and return bytes written."""
        if len(pcm_bytes) % self._frame_size != 0:
            raise ValueError(
                f"PCM buffer length ({len(pcm_bytes)} bytes) is not aligned to frame size "
                f"({self._frame_size} bytes)."
            )

        with self._lock:
            if self._closed or self._wav is None:
                raise RuntimeError("Cannot write to a closed WavStreamWriter.")
            if not pcm_bytes:
                return 0
            self._wav.writeframesraw(pcm_bytes)
            self._bytes_written += len(pcm_bytes)
            return len(pcm_bytes)

    def close(self) -> None:
        """Finalize WAV headers and close the underlying file (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            wav = self._wav
            self._wav = None
            if wav is not None:
                wav.close()

    def __enter__(self) -> WavStreamWriter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


StreamKind = Literal["sink", "source"]


class DualStreamWavMixer:
    """Thread-safe incremental WAV mixer combining sink and microphone PCM streams."""

    def __init__(
        self,
        path: Path | str,
        *,
        sample_rate: int = 48000,
        channels: int = 2,
        sample_width: int = 2,
        max_skew_chunks: int = 3,
    ) -> None:
        if max_skew_chunks < 1:
            raise ValueError(f"max_skew_chunks must be >= 1, got {max_skew_chunks}")

        self._writer = WavStreamWriter(
            path,
            sample_rate=sample_rate,
            channels=channels,
            sample_width=sample_width,
        )
        self._max_skew_chunks = max_skew_chunks
        self._lock = threading.Lock()
        self._queues: dict[StreamKind, deque[bytes]] = {
            "sink": deque(),
            "source": deque(),
        }
        self._ended: set[StreamKind] = set()
        self._closed = False

    @property
    def path(self) -> Path:
        return self._writer.path

    @property
    def sample_rate(self) -> int:
        return self._writer.sample_rate

    @property
    def channels(self) -> int:
        return self._writer.channels

    @property
    def sample_width(self) -> int:
        return self._writer.sample_width

    @property
    def bytes_written(self) -> int:
        return self._writer.bytes_written

    @property
    def frames_written(self) -> int:
        return self._writer.frames_written

    @property
    def is_closed(self) -> bool:
        return self._closed

    @staticmethod
    def _validate_stream(stream: str) -> StreamKind:
        if stream not in ("sink", "source"):
            raise ValueError(f"stream must be 'sink' or 'source', got {stream!r}")
        return stream  # type: ignore[return-value]

    @staticmethod
    def _other_stream(stream: StreamKind) -> StreamKind:
        return "source" if stream == "sink" else "sink"

    def _drain_pairs_unlocked(self) -> int:
        written = 0
        sink_q = self._queues["sink"]
        source_q = self._queues["source"]
        while sink_q and source_q:
            mixed = mix_pcm_s16le(
                sink_q.popleft(),
                source_q.popleft(),
                channels=self.channels,
            )
            written += self._writer.write(mixed)
        return written

    def _drain_single_unlocked(self, stream: StreamKind) -> int:
        written = 0
        queue = self._queues[stream]
        while queue:
            written += self._writer.write(queue.popleft())
        return written

    def write(
        self,
        stream: StreamKind,
        pcm_bytes: bytes,
        *,
        channels: int | None = None,
    ) -> int:
        """Queue PCM bytes for ``stream`` and flush mixed or skew-exceeded chunks."""
        kind = self._validate_stream(stream)
        src_channels = self.channels if channels is None else channels
        if src_channels == self.channels:
            frame_size = self.channels * self.sample_width
            if len(pcm_bytes) % frame_size != 0:
                raise ValueError(
                    f"PCM buffer length ({len(pcm_bytes)} bytes) is not aligned to "
                    f"frame size ({frame_size} bytes)."
                )
            normalized = pcm_bytes
        else:
            normalized = mix_pcm_s16le(
                b"",
                pcm_bytes,
                channels=self.channels,
                secondary_channels=src_channels,
            )

        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot write to a closed DualStreamWavMixer.")
            if not normalized:
                return 0

            other = self._other_stream(kind)
            if other in self._ended and not self._queues[other] and not self._queues[kind]:
                return self._writer.write(normalized)

            self._queues[kind].append(normalized)
            written = self._drain_pairs_unlocked()
            if other in self._ended:
                written += self._drain_single_unlocked(kind)
            else:
                while len(self._queues[kind]) > self._max_skew_chunks:
                    written += self._writer.write(self._queues[kind].popleft())
            return written

    def mark_stream_ended(self, stream: StreamKind) -> int:
        """Mark a stream as ended so the remaining stream flushes without waiting."""
        kind = self._validate_stream(stream)
        other = self._other_stream(kind)
        with self._lock:
            self._ended.add(kind)
            if self._closed:
                return 0
            written = self._drain_pairs_unlocked()
            written += self._drain_single_unlocked(other)
            return written

    def close(self) -> None:
        """Drain remaining audio chunks and finalize the underlying WAV file (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._ended.update(("sink", "source"))
            try:
                self._drain_pairs_unlocked()
                self._drain_single_unlocked("sink")
                self._drain_single_unlocked("source")
            finally:
                self._closed = True
                self._writer.close()

    def __enter__(self) -> DualStreamWavMixer:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
