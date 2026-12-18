"""Cosine similarity matching, incremental speaker centroids and voice registry."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from config import DEFAULT_DIARIZATION_SIMILARITY_THRESHOLD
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


def _validate_threshold(threshold: float, name: str = "similarity_threshold") -> float:
    _require_finite(threshold, name)
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"{name} must be between 0.0 and 1.0, got {threshold}")
    return float(threshold)


def _validate_non_negative(value: float, name: str) -> float:
    _require_finite(value, name)
    if value < 0.0:
        raise ValueError(f"{name} must be >= 0.0, got {value}")
    return float(value)


class VoiceRegistry:
    """In-memory speaker voice registry with cosine matching and incremental centroids."""

    def __init__(
        self,
        *,
        similarity_threshold: float = DEFAULT_DIARIZATION_SIMILARITY_THRESHOLD,
        min_new_voice_duration_s: float = 1.5,
        short_segment_similarity_threshold: float = 0.35,
        voice_label_prefix: str = "Voz",
    ) -> None:
        self._similarity_threshold = _validate_threshold(similarity_threshold)
        self._min_new_voice_duration_s = _validate_non_negative(
            min_new_voice_duration_s, "min_new_voice_duration_s"
        )
        self._short_segment_similarity_threshold = _validate_threshold(
            short_segment_similarity_threshold, "short_segment_similarity_threshold"
        )
        self._voice_label_prefix = _require_non_empty_str(
            voice_label_prefix, "voice_label_prefix"
        )
        self._entries: dict[str, _VoiceEntry] = {}
        self._next_index: int = 1
        self._last_voice_id: str | None = None

    @property
    def similarity_threshold(self) -> float:
        """Current cosine similarity threshold required to match an existing voice."""
        return self._similarity_threshold

    @property
    def min_new_voice_duration_s(self) -> float:
        """Minimum speech duration (s) required to create a new voice or update a centroid."""
        return self._min_new_voice_duration_s

    @property
    def short_segment_similarity_threshold(self) -> float:
        """Lower similarity floor used to match short segments without creating new voices."""
        return self._short_segment_similarity_threshold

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
        duration_s: float | None = None,
    ) -> VoiceMatchResult | None:
        """Match an embedding to the closest voice or create a new sequential voice profile.

        Short segments (``duration_s < min_new_voice_duration_s``) never create new voices and
        never update existing centroids, preventing spurious voice splits and centroid drift.
        """
        if duration_s is not None:
            speech_s = _validate_non_negative(duration_s, "duration_s")
            is_short = speech_s < self._min_new_voice_duration_s
        else:
            speech_s = 0.0
            is_short = False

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
            if not is_short:
                new_sum = best_entry.embedding_sum + unit.astype(np.float64)
                sum_norm = float(np.linalg.norm(new_sum))
                if math.isfinite(sum_norm) and sum_norm > 0.0:
                    best_entry.embedding_sum = new_sum
                    best_entry.centroid = (new_sum / sum_norm).astype(np.float32)
                else:
                    # Guard against antipodal cancellation when threshold is configured near 0.
                    best_entry.embedding_sum = unit.astype(np.float64, copy=True)
                    best_entry.centroid = unit.copy()

                best_entry.sample_count += 1
                centroid_updated = True
            else:
                centroid_updated = False

            best_entry.total_speech_s += speech_s
            self._last_voice_id = best_entry.voice_id
            return VoiceMatchResult(
                voice_id=best_entry.voice_id,
                speaker_name=best_entry.speaker_name,
                similarity=best_similarity,
                is_new_voice=False,
                is_enrolled=best_entry.is_enrolled,
                sample_count=best_entry.sample_count,
                centroid_updated=centroid_updated,
            )

        if not is_short:
            voice_id = self._allocate_voice_id()
            entry = _VoiceEntry(
                voice_id=voice_id,
                display_name=None,
                embedding_sum=unit.astype(np.float64, copy=True),
                centroid=unit.copy(),
                sample_count=1,
                total_speech_s=speech_s,
            )
            self._entries[voice_id] = entry
            self._last_voice_id = voice_id
            return VoiceMatchResult(
                voice_id=entry.voice_id,
                speaker_name=entry.speaker_name,
                similarity=best_similarity,
                is_new_voice=True,
                is_enrolled=False,
                sample_count=1,
                centroid_updated=True,
            )

        short_floor = min(self._short_segment_similarity_threshold, self._similarity_threshold)
        if (
            best_entry is not None
            and best_similarity is not None
            and best_similarity >= short_floor
        ):
            best_entry.total_speech_s += speech_s
            self._last_voice_id = best_entry.voice_id
            return VoiceMatchResult(
                voice_id=best_entry.voice_id,
                speaker_name=best_entry.speaker_name,
                similarity=best_similarity,
                is_new_voice=False,
                is_enrolled=best_entry.is_enrolled,
                sample_count=best_entry.sample_count,
                centroid_updated=False,
            )

        if self._last_voice_id is not None and self._last_voice_id in self._entries:
            last_entry = self._entries[self._last_voice_id]
            last_similarity = cosine_similarity(unit, last_entry.centroid)
            last_entry.total_speech_s += speech_s
            return VoiceMatchResult(
                voice_id=last_entry.voice_id,
                speaker_name=last_entry.speaker_name,
                similarity=last_similarity,
                is_new_voice=False,
                is_enrolled=last_entry.is_enrolled,
                sample_count=last_entry.sample_count,
                centroid_updated=False,
            )

        return None

    def merge_voices(self, source_voice_id: str, target_voice_id: str) -> VoiceProfile:
        """Merge ``source_voice_id`` into ``target_voice_id`` and remove the source entry."""
        source_id = _require_non_empty_str(source_voice_id, "source_voice_id")
        target_id = _require_non_empty_str(target_voice_id, "target_voice_id")
        if source_id == target_id:
            raise ValueError(f"Cannot merge voice '{source_id}' into itself.")

        source = self._entries.get(source_id)
        if source is None:
            raise VoiceNotFoundError(f"Voice '{source_id}' was not found in the registry.")
        target = self._entries.get(target_id)
        if target is None:
            raise VoiceNotFoundError(f"Voice '{target_id}' was not found in the registry.")

        combined_sum = target.embedding_sum + source.embedding_sum
        sum_norm = float(np.linalg.norm(combined_sum))
        if math.isfinite(sum_norm) and sum_norm > 0.0:
            target.embedding_sum = combined_sum
            target.centroid = (combined_sum / sum_norm).astype(np.float32)
        else:
            dominant = source if source.sample_count > target.sample_count else target
            target.embedding_sum = dominant.embedding_sum.copy()
            target.centroid = dominant.centroid.copy()

        target.sample_count += source.sample_count
        target.total_speech_s += source.total_speech_s
        if target.display_name is None and source.display_name is not None:
            target.display_name = source.display_name

        del self._entries[source_id]
        if self._last_voice_id == source_id:
            self._last_voice_id = target_id
        return target.to_profile()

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
            self._last_voice_id = None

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
        self._last_voice_id = None
