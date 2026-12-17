"""PCM audio conversion utilities (s16le stereo -> float32 mono 16 kHz)."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import resample_poly

PCM_S16_SAMPLE_WIDTH = 2
TARGET_SAMPLE_RATE = 16000
_INT16_SCALE = 32768.0


def pcm_s16le_to_float32(pcm_bytes: bytes, *, channels: int) -> np.ndarray:
    """Decode raw little-endian 16-bit PCM bytes into a 2D float32 array (frames, channels)."""
    if channels <= 0:
        raise ValueError(f"channels must be positive, got {channels}")

    frame_size = channels * PCM_S16_SAMPLE_WIDTH
    if len(pcm_bytes) % frame_size != 0:
        raise ValueError(
            f"PCM buffer length ({len(pcm_bytes)} bytes) is not aligned to frame size "
            f"({frame_size} bytes for {channels} channels)."
        )

    if not pcm_bytes:
        return np.empty((0, channels), dtype=np.float32)

    int16_samples = np.frombuffer(pcm_bytes, dtype="<i2")
    float_samples = int16_samples.astype(np.float32) / _INT16_SCALE
    return float_samples.reshape(-1, channels)


def downmix_to_mono(samples: np.ndarray) -> np.ndarray:
    """Average multi-channel float32 samples into a 1D mono float32 array."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got {arr.ndim}D.")
    if arr.shape[1] == 0:
        raise ValueError("Audio array must have at least one channel.")
    if arr.shape[1] == 1:
        return arr[:, 0]
    if arr.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)
    return arr.mean(axis=1, dtype=np.float32)


def resample_mono(
    samples: np.ndarray,
    *,
    source_rate: int,
    target_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Resample a 1D mono float32 signal to target_rate using polyphase filtering."""
    if source_rate <= 0:
        raise ValueError(f"source_rate must be positive, got {source_rate}")
    if target_rate <= 0:
        raise ValueError(f"target_rate must be positive, got {target_rate}")

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D mono audio array, got {arr.ndim}D.")

    if arr.size == 0 or source_rate == target_rate:
        return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)

    gcd = math.gcd(source_rate, target_rate)
    up = target_rate // gcd
    down = source_rate // gcd

    resampled = resample_poly(arr, up, down)
    return np.clip(resampled, -1.0, 1.0).astype(np.float32, copy=False)


def pcm_s16le_to_mono_16k(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 48000,
    channels: int = 2,
    target_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Convert raw s16le PCM bytes into a 1D float32 mono array at 16 kHz in [-1.0, 1.0]."""
    float_samples = pcm_s16le_to_float32(pcm_bytes, channels=channels)
    mono = downmix_to_mono(float_samples)
    return resample_mono(mono, source_rate=sample_rate, target_rate=target_rate)
