"""Speaker diarization module (pyannote.audio + speaker embeddings + voice enrollment)."""

from diarization.engine import GATED_MODEL_URLS, PyannoteDiarizer
from diarization.models import (
    DEFAULT_DIARIZATION_MODEL,
    DiarizationConfig,
    DiarizationDeviceResolution,
    DiarizationError,
    DiarizationLoadError,
    DiarizationStatusEvent,
    DiarizationStatusType,
    DiarizedSegment,
    EmbeddingExtractionError,
    ExtractedEmbedding,
    GatedModelAccessError,
    MissingHFTokenError,
    SpeakerTurn,
    VoiceDetectedEvent,
    VoiceMatchResult,
    VoiceNotFoundError,
    VoiceProfile,
    VoiceRenamedEvent,
)
from diarization.session import SpeakerDiarizationSession
from diarization.voices import VoiceRegistry, cosine_similarity, normalize_embedding

__all__ = [
    "DEFAULT_DIARIZATION_MODEL",
    "DiarizationConfig",
    "DiarizationDeviceResolution",
    "DiarizationError",
    "DiarizationLoadError",
    "DiarizationStatusEvent",
    "DiarizationStatusType",
    "DiarizedSegment",
    "EmbeddingExtractionError",
    "ExtractedEmbedding",
    "GATED_MODEL_URLS",
    "GatedModelAccessError",
    "MissingHFTokenError",
    "PyannoteDiarizer",
    "SpeakerDiarizationSession",
    "SpeakerTurn",
    "VoiceDetectedEvent",
    "VoiceMatchResult",
    "VoiceNotFoundError",
    "VoiceProfile",
    "VoiceRegistry",
    "VoiceRenamedEvent",
    "cosine_similarity",
    "normalize_embedding",
]
