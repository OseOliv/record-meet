"""Cosine similarity matching, incremental speaker centroids and voice registry."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from diarization.models import (
    VoiceMatchResult,
    VoiceNotFoundError,
    VoiceProfile,
    _normalize_unit_vector,
    _require_finite,
    _require_non_empty_str,
)


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    """Validate and L2-normalize a 1D speaker embedding into float32."""
    return _normalize_unit_vector(embedding, "embedding")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity in ``[-1.0, 1.0]`` between two 1D speaker embeddings."""
    unit_a = normalize_embedding(a)
    unit_b = normalize_embedding(b)
    if unit_a.shape != unit_b.shape:
        raise ValueError(
            f"embeddings must have matching dimensions, got {unit_a.shape[0]} and {unit_b.shape[0]}"
        )
    dot = float(np.dot(unit_a.astype(np.float64), unit_b.astype(np.float64)))
    if dot > 1.0:
        return 1.0
    if dot < -1.0:
        return -1.0
    return dot


@dataclass
class _VoiceEntry:
    voice_id: str
    display_name: str | None
    embedding_sum: np.ndarray
    centroid: np.ndarray
    sample_count: int
    total_speech_s: float

    @property
    def speaker_name(self) -> str:
        return self.display_name or self.voice_id

    @property
    def is_enrolled(self) -> bool:
        return bool(self.display_name)

    def to_profile(self) -> VoiceProfile:
        return VoiceProfile(
            voice_id=self.voice_id,
            display_name=self.display_name,
            centroid=self.centroid.copy(),
            sample_count=self.sample_count,
            total_speech_s=self.total_speech_s,
        )


def _validate_threshold(threshold: float) -> float:
    _require_finite(threshold, "similarity_threshold")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(
            f"similarity_threshold must be between 0.0 and 1.0, got {threshold}"
        )
    return float(threshold)


class VoiceRegistry:
    """In-memory speaker voice registry with cosine matching and incremental centroids."""

    def __init__(
        self,
        *,
        similarity_threshold: float = 0.75,
        voice_label_prefix: str = "Voz",
    ) -> None:
        self._similarity_threshold = _validate_threshold(similarity_threshold)
        self._voice_label_prefix = _require_non_empty_str(
            voice_label_prefix, "voice_label_prefix"
        )
        self._entries: dict[str, _VoiceEntry] = {}
        self._next_index: int = 1

    @property
    def similarity_threshold(self) -> float:
        """Current cosine similarity threshold required to match an existing voice."""
        return self._similarity_threshold

    @property
    def voice_label_prefix(self) -> str:
        """Prefix used for auto-generated speaker voice IDs (e.g. ``Voz 1``)."""
        return self._voice_label_prefix

    def __len__(self) -> int:
        return len(self._entries)

    def set_similarity_threshold(self, threshold: float) -> None:
        """Update the cosine similarity threshold used for future voice matches."""
        self._similarity_threshold = _validate_threshold(threshold)

    def _allocate_voice_id(self) -> str:
        while True:
            candidate = f"{self._voice_label_prefix} {self._next_index}"
            self._next_index += 1
            if candidate not in self._entries:
                return candidate

    def identify_or_create(
        self,
        embedding: np.ndarray,
        *,
        duration_s: float = 0.0,
    ) -> VoiceMatchResult:
        """Match an embedding to the closest voice or create a new sequential voice profile."""
        _require_finite(duration_s, "duration_s")
        if duration_s < 0.0:
            raise ValueError(f"duration_s must be non-negative, got {duration_s}")

        unit = normalize_embedding(embedding)

        best_entry: _VoiceEntry | None = None
        best_similarity: float | None = None
        for entry in self._entries.values():
            sim = cosine_similarity(unit, entry.centroid)
            if best_similarity is None or sim > best_similarity:
                best_similarity = sim
                best_entry = entry

        if (
            best_entry is not None
            and best_similarity is not None
            and best_similarity >= self._similarity_threshold
        ):
            new_sum = best_entry.embedding_sum + unit.astype(np.float64)
            sum_norm = float(np.linalg.norm(new_sum))
            if math.isfinite(sum_norm) and sum_norm > 0.0:
                best_entry.embedding_sum = new_sum
                best_entry.centroid = (new_sum / sum_norm).astype(np.float32)
            else:
                # Guard against exact antipodal cancellation when threshold is configured near 0.
                best_entry.embedding_sum = unit.astype(np.float64, copy=True)
                best_entry.centroid = unit.copy()

            best_entry.sample_count += 1
            best_entry.total_speech_s += float(duration_s)
            return VoiceMatchResult(
                voice_id=best_entry.voice_id,
                speaker_name=best_entry.speaker_name,
                similarity=best_similarity,
                is_new_voice=False,
                is_enrolled=best_entry.is_enrolled,
                sample_count=best_entry.sample_count,
            )

        voice_id = self._allocate_voice_id()
        entry = _VoiceEntry(
            voice_id=voice_id,
            display_name=None,
            embedding_sum=unit.astype(np.float64, copy=True),
            centroid=unit.copy(),
            sample_count=1,
            total_speech_s=float(duration_s),
        )
        self._entries[voice_id] = entry
        return VoiceMatchResult(
            voice_id=entry.voice_id,
            speaker_name=entry.speaker_name,
            similarity=best_similarity,
            is_new_voice=True,
            is_enrolled=False,
            sample_count=1,
        )

    def enroll_voice(self, voice_id: str, name: str) -> tuple[VoiceProfile, str]:
        """Associate a human-readable display name with an existing voice ID."""
        normalized_id = _require_non_empty_str(voice_id, "voice_id")
        entry = self._entries.get(normalized_id)
        if entry is None:
            raise VoiceNotFoundError(f"Voice '{normalized_id}' was not found in the registry.")

        clean_name = _require_non_empty_str(name, "name")
        previous_name = entry.speaker_name
        entry.display_name = clean_name
        return entry.to_profile(), previous_name

    def get_voice(self, voice_id: str) -> VoiceProfile | None:
        """Return a snapshot of the requested ``VoiceProfile``, or None if absent."""
        entry = self._entries.get(voice_id.strip()) if isinstance(voice_id, str) else None
        if entry is None:
            return None
        return entry.to_profile()

    def list_voices(self) -> list[VoiceProfile]:
        """Return snapshots of all registered voice profiles in insertion order."""
        return [entry.to_profile() for entry in self._entries.values()]

    def export_profiles(self) -> list[dict[str, Any]]:
        """Export all registered voice profiles as JSON-compatible dictionaries."""
        return [entry.to_profile().to_dict() for entry in self._entries.values()]

    def load_profiles(
        self,
        profiles: Sequence[VoiceProfile | Mapping[str, Any]],
        *,
        replace: bool = True,
    ) -> None:
        """Load persisted voice profiles and advance the sequence counter to avoid ID collisions."""
        parsed: list[VoiceProfile] = []
        for item in profiles:
            if isinstance(item, VoiceProfile):
                parsed.append(item)
            elif isinstance(item, Mapping):
                parsed.append(VoiceProfile.from_dict(item))
            else:
                raise ValueError(
                    f"Expected VoiceProfile or mapping, got {type(item).__name__}"
                )

        if replace:
            self._entries.clear()
            self._next_index = 1

        prefix_with_space = f"{self._voice_label_prefix} "
        for profile in parsed:
            unit = profile.centroid.astype(np.float32, copy=True)
            weighted_sum = unit.astype(np.float64) * float(profile.sample_count)
            self._entries[profile.voice_id] = _VoiceEntry(
                voice_id=profile.voice_id,
                display_name=profile.display_name,
                embedding_sum=weighted_sum,
                centroid=unit,
                sample_count=profile.sample_count,
                total_speech_s=profile.total_speech_s,
            )
            if profile.voice_id.startswith(prefix_with_space):
                suffix = profile.voice_id[len(prefix_with_space) :].strip()
                if suffix.isdigit():
                    self._next_index = max(self._next_index, int(suffix) + 1)

    def reset(self) -> None:
        """Clear all registered voices and reset the sequential voice counter."""
        self._entries.clear()
        self._next_index = 1
