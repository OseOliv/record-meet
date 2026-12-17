"""Audio capture module (PipeWire / pw-record)."""

from record_meet.audio.capture import PipeWireAudioCapture
from record_meet.audio.models import (
    AudioCaptureConfig,
    AudioChunk,
    AudioSinkInfo,
    DefaultSinkNotFoundError,
    PipeWireError,
    PipeWireUnavailableError,
)
from record_meet.audio.pipewire import (
    DefaultSinkMonitor,
    build_pw_record_command,
    extract_default_sink_name_from_metadata_events,
    parse_pw_dump_default_sink,
    parse_wpctl_inspect,
    resolve_default_sink,
)
from record_meet.audio.processing import (
    PCM_S16_SAMPLE_WIDTH,
    TARGET_SAMPLE_RATE,
    downmix_to_mono,
    pcm_s16le_to_float32,
    pcm_s16le_to_mono_16k,
    resample_mono,
)
from record_meet.audio.wav_writer import WavStreamWriter

__all__ = [
    "AudioCaptureConfig",
    "AudioChunk",
    "AudioSinkInfo",
    "DefaultSinkMonitor",
    "DefaultSinkNotFoundError",
    "PCM_S16_SAMPLE_WIDTH",
    "PipeWireAudioCapture",
    "PipeWireError",
    "PipeWireUnavailableError",
    "TARGET_SAMPLE_RATE",
    "WavStreamWriter",
    "build_pw_record_command",
    "downmix_to_mono",
    "extract_default_sink_name_from_metadata_events",
    "parse_pw_dump_default_sink",
    "parse_wpctl_inspect",
    "pcm_s16le_to_float32",
    "pcm_s16le_to_mono_16k",
    "resample_mono",
    "resolve_default_sink",
]
