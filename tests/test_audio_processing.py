"""Tests for audio models, PCM processing and incremental WAV writing."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from audio.models import AudioCaptureConfig, AudioChunk, AudioSinkInfo
from audio.processing import (
    downmix_to_mono,
    mix_pcm_s16le,
    pcm_s16le_to_float32,
    pcm_s16le_to_mono_16k,
    resample_mono,
)
from audio.wav_writer import DualStreamWavMixer, WavStreamWriter
from config import Settings


def test_audio_sink_info_target_spec_prefers_serial() -> None:
    sink_with_serial = AudioSinkInfo(
        node_id=48,
        serial="48",
        node_name="alsa_output.pci-0000_00_1f.3.analog-stereo",
        description="Built-in Audio",
    )
    assert sink_with_serial.target_spec == "48"

    sink_without_serial = AudioSinkInfo(
        node_id=48,
        serial=None,
        node_name="alsa_output.pci-0000_00_1f.3.analog-stereo",
        description="Built-in Audio",
    )
    assert sink_without_serial.target_spec == "alsa_output.pci-0000_00_1f.3.analog-stereo"


def test_audio_capture_config_defaults_and_derived_sizes() -> None:
    config = AudioCaptureConfig()
    assert config.frame_size == 4
    assert config.frames_per_chunk == 9600
    assert config.bytes_per_chunk == 38400


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_duration_ms": 50},
        {"chunk_duration_ms": 501},
        {"latency_ms": 5},
        {"latency_ms": 600},
        {"sample_rate": 0},
        {"channels": 0},
        {"sample_width": 4},
        {"sink_poll_interval_s": 0},
        {"startup_timeout_s": -1},
        {"stop_timeout_s": 0},
        {"pw_record_bin": "   "},
    ],
)
def test_audio_capture_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        AudioCaptureConfig(**kwargs)  # type: ignore[arg-type]


def test_audio_capture_config_from_settings_integrates_save_wav_and_data_dir(
    tmp_path: Path,
) -> None:
    settings_disabled = Settings(_env_file=None, data_dir=tmp_path, save_wav=False)
    cfg_disabled = AudioCaptureConfig.from_settings(settings_disabled)
    assert cfg_disabled.wav_path is None

    settings_enabled = Settings(_env_file=None, data_dir=tmp_path, save_wav=True)
    cfg_named = AudioCaptureConfig.from_settings(settings_enabled, session_name="weekly-sync")
    assert cfg_named.wav_path == tmp_path / "recordings" / "weekly-sync.wav"

    cfg_auto = AudioCaptureConfig.from_settings(settings_enabled)
    assert cfg_auto.wav_path is not None
    assert cfg_auto.wav_path.parent == tmp_path / "recordings"
    assert cfg_auto.wav_path.suffix == ".wav"

    explicit_wav = tmp_path / "custom.wav"
    cfg_explicit = AudioCaptureConfig.from_settings(settings_disabled, wav_path=explicit_wav)
    assert cfg_explicit.wav_path == explicit_wav


@pytest.mark.parametrize("bad_name", ["../escape", "sub/dir", r"sub\dir", ".", "..", "a..b"])
def test_audio_capture_config_from_settings_rejects_unsafe_session_name(
    tmp_path: Path,
    bad_name: str,
) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path, save_wav=True)
    with pytest.raises(ValueError, match="session_name"):
        AudioCaptureConfig.from_settings(settings, session_name=bad_name)


def test_pcm_s16le_to_float32_extremes_and_empty() -> None:
    samples_i16 = np.array([-32768, 32767, 0, 16384], dtype="<i2")
    decoded = pcm_s16le_to_float32(samples_i16.tobytes(), channels=2)

    assert decoded.dtype == np.float32
    assert decoded.shape == (2, 2)
    assert decoded[0, 0] == pytest.approx(-1.0)
    assert decoded[0, 1] == pytest.approx(32767 / 32768.0)
    assert decoded[1, 0] == pytest.approx(0.0)
    assert decoded[1, 1] == pytest.approx(0.5)

    empty = pcm_s16le_to_float32(b"", channels=2)
    assert empty.dtype == np.float32
    assert empty.shape == (0, 2)


def test_pcm_s16le_to_float32_rejects_misaligned_buffer() -> None:
    with pytest.raises(ValueError, match="not aligned"):
        pcm_s16le_to_float32(b"\x00\x01\x02", channels=2)


def test_downmix_to_mono_averages_channels() -> None:
    stereo = np.array([[1.0, -1.0], [0.5, 0.5], [-0.5, 0.0]], dtype=np.float32)
    mono = downmix_to_mono(stereo)
    assert mono.dtype == np.float32
    assert mono.shape == (3,)
    np.testing.assert_allclose(mono, [0.0, 0.5, -0.25], atol=1e-6)

    already_mono = np.array([0.1, -0.2], dtype=np.float32)
    np.testing.assert_allclose(downmix_to_mono(already_mono), already_mono)


def test_resample_mono_48k_to_16k_preserves_tone_and_bounds() -> None:
    duration_s = 0.2
    source_rate = 48000
    t = np.arange(int(source_rate * duration_s), dtype=np.float32) / source_rate
    tone = (0.8 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    resampled = resample_mono(tone, source_rate=source_rate, target_rate=16000)
    assert resampled.dtype == np.float32
    assert resampled.shape == (3200,)
    assert float(np.min(resampled)) >= -1.0
    assert float(np.max(resampled)) <= 1.0

    # Verify dominant FFT frequency remains ~440 Hz after 3x decimation.
    spectrum = np.abs(np.fft.rfft(resampled))
    freqs = np.fft.rfftfreq(resampled.size, d=1.0 / 16000)
    peak_freq = float(freqs[int(np.argmax(spectrum))])
    assert abs(peak_freq - 440.0) <= 10.0

    same_rate = resample_mono(resampled, source_rate=16000, target_rate=16000)
    np.testing.assert_allclose(same_rate, resampled)

    empty = resample_mono(np.empty((0,), dtype=np.float32), source_rate=48000, target_rate=16000)
    assert empty.size == 0
    assert empty.dtype == np.float32


def test_audio_chunk_to_mono_16k_end_to_end() -> None:
    num_frames = 9600  # 200 ms at 48 kHz
    t = np.arange(num_frames, dtype=np.float32) / 48000.0
    wave_i16 = (np.sin(2.0 * np.pi * 1000.0 * t) * 16000.0).astype("<i2")
    stereo_i16 = np.column_stack([wave_i16, wave_i16])
    pcm_bytes = stereo_i16.tobytes()

    chunk = AudioChunk(
        pcm_s16le=pcm_bytes,
        sample_rate=48000,
        channels=2,
        sample_width=2,
        sequence=0,
        timestamp_s=0.0,
        duration_s=0.2,
        sink_name="test-sink",
    )
    mono_16k = chunk.to_mono_16k()
    direct = pcm_s16le_to_mono_16k(pcm_bytes, sample_rate=48000, channels=2)

    assert mono_16k.dtype == np.float32
    assert mono_16k.shape == (3200,)
    np.testing.assert_allclose(mono_16k, direct)


def test_wav_stream_writer_incremental_write_and_idempotent_close(tmp_path: Path) -> None:
    wav_path = tmp_path / "nested" / "dir" / "session.wav"
    part1 = b"\x01\x00\x02\x00" * 100
    part2 = b"\x03\x00\x04\x00" * 50

    writer = WavStreamWriter(wav_path, sample_rate=48000, channels=2, sample_width=2)
    assert writer.write(part1) == len(part1)
    assert writer.write(part2) == len(part2)
    assert writer.bytes_written == len(part1) + len(part2)
    assert writer.frames_written == 150

    with pytest.raises(ValueError, match="not aligned"):
        writer.write(b"\x00\x01")

    writer.close()
    writer.close()  # idempotent
    assert writer.is_closed

    with pytest.raises(RuntimeError, match="closed"):
        writer.write(part1)

    with wave.open(str(wav_path), "rb") as reader:
        assert reader.getnchannels() == 2
        assert reader.getsampwidth() == 2
        assert reader.getframerate() == 48000
        assert reader.getnframes() == 150
        assert reader.readframes(150) == part1 + part2


def test_wav_stream_writer_context_manager_closes_on_exception(tmp_path: Path) -> None:
    wav_path = tmp_path / "aborted.wav"
    payload = b"\x10\x00\x20\x00" * 20

    with pytest.raises(RuntimeError, match="boom"):
        with WavStreamWriter(wav_path, sample_rate=48000, channels=2, sample_width=2) as writer:
            writer.write(payload)
            raise RuntimeError("boom")

    with wave.open(str(wav_path), "rb") as reader:
        assert reader.getnframes() == 20
        assert reader.readframes(20) == payload


def test_mix_pcm_s16le_saturates_without_wraparound_and_upmixes_mono() -> None:
    primary = np.array([[30000, -30000], [1000, -1000]], dtype="<i2").tobytes()
    secondary = np.array([[10000, -10000], [500, -500]], dtype="<i2").tobytes()

    mixed_bytes = mix_pcm_s16le(primary, secondary, channels=2)
    mixed = np.frombuffer(mixed_bytes, dtype="<i2").reshape(-1, 2)
    np.testing.assert_array_equal(mixed, np.array([[32767, -32768], [1500, -1500]], dtype="<i2"))

    # Mono secondary upmixed into stereo + zero-padded shorter primary.
    short_primary = np.array([[100, 200]], dtype="<i2").tobytes()
    mono_secondary = np.array([[50], [300]], dtype="<i2").tobytes()
    upmixed = np.frombuffer(
        mix_pcm_s16le(short_primary, mono_secondary, channels=2, secondary_channels=1),
        dtype="<i2",
    ).reshape(-1, 2)
    np.testing.assert_array_equal(upmixed, np.array([[150, 250], [300, 300]], dtype="<i2"))

    assert mix_pcm_s16le(b"", b"", channels=2) == b""

    with pytest.raises(ValueError, match="not aligned"):
        mix_pcm_s16le(b"\x00\x01", b"", channels=2)


def test_dual_stream_wav_mixer_sync_skew_and_single_stream_fallback(tmp_path: Path) -> None:
    wav_path = tmp_path / "mixed.wav"
    sink_chunk = np.array([[1000, 1000]] * 10, dtype="<i2").tobytes()
    mic_chunk = np.array([[500, 500]] * 10, dtype="<i2").tobytes()

    mixer = DualStreamWavMixer(
        wav_path,
        sample_rate=48000,
        channels=2,
        sample_width=2,
        max_skew_chunks=2,
    )
    # Pairing sink + source writes mixed frames immediately.
    assert mixer.write("sink", sink_chunk) == 0
    assert mixer.write("source", mic_chunk) == len(sink_chunk)

    # Skew overflow flushes excess sink chunks without blocking when source pauses.
    assert mixer.write("sink", sink_chunk) == 0
    assert mixer.write("sink", sink_chunk) == 0
    assert mixer.write("sink", sink_chunk) == len(sink_chunk)

    # Ending source flushes buffered sink chunks and passes subsequent sink chunks directly.
    assert mixer.mark_stream_ended("source") == len(sink_chunk) * 2
    assert mixer.write("sink", sink_chunk) == len(sink_chunk)

    mixer.close()
    mixer.close()  # idempotent
    assert mixer.is_closed

    with wave.open(str(wav_path), "rb") as reader:
        assert reader.getnchannels() == 2
        assert reader.getsampwidth() == 2
        assert reader.getframerate() == 48000
        assert reader.getnframes() == 50
        samples = np.frombuffer(reader.readframes(50), dtype="<i2").reshape(-1, 2)
        np.testing.assert_array_equal(samples[:10], np.full((10, 2), 1500, dtype="<i2"))
        np.testing.assert_array_equal(samples[10:], np.full((40, 2), 1000, dtype="<i2"))
