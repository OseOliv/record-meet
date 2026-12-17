"""Speech transcription module (Silero VAD + faster-whisper)."""

from transcription.buffer import DISCONTINUITY_TOLERANCE_S, SpeechWindowBuffer
from transcription.engine import WhisperTranscriber
from transcription.models import (
    AudioWindow,
    DeviceResolution,
    ModelLoadError,
    TranscribedSegment,
    TranscriptionConfig,
    TranscriptionError,
    VadConfig,
    format_timestamp_mmss,
)
from transcription.pipeline import StreamingTranscriber

__all__ = [
    "AudioWindow",
    "DISCONTINUITY_TOLERANCE_S",
    "DeviceResolution",
    "ModelLoadError",
    "SpeechWindowBuffer",
    "StreamingTranscriber",
    "TranscribedSegment",
    "TranscriptionConfig",
    "TranscriptionError",
    "VadConfig",
    "WhisperTranscriber",
    "format_timestamp_mmss",
]
