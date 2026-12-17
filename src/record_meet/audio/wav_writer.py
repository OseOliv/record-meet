"""Incremental WAV stream writer backed by the Python stdlib wave module."""

from __future__ import annotations

import threading
import wave
from pathlib import Path
from types import TracebackType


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
