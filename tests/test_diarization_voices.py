"""Tests for cosine similarity, incremental centroids and VoiceRegistry."""

from __future__ import annotations

import numpy as np
import pytest

from diarization.models import VoiceNotFoundError
from diarization.voices import VoiceRegistry, cosine_similarity, normalize_embedding


class TestVectorHelpers:
    def test_normalize_embedding_returns_unit_float32(self) -> None:
        vec = normalize_embedding(np.array([3.0, 4.0], dtype=np.float64))
        assert vec.dtype == np.float32
        assert np.allclose(vec, np.array([0.6, 0.8], dtype=np.float32))
        assert np.linalg.norm(vec) == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "bad",
        [
            np.array([], dtype=np.float32),
            np.zeros(4, dtype=np.float32),
            np.ones((2, 2), dtype=np.float32),
            np.array([1.0, float("nan")], dtype=np.float32),
            np.array([1.0, float("inf")], dtype=np.float32),
        ],
    )
    def test_normalize_embedding_rejects_invalid_inputs(self, bad: np.ndarray) -> None:
        with pytest.raises(ValueError):
            normalize_embedding(bad)

    def test_cosine_similarity_values_and_dimension_check(self) -> None:
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        c = np.array([-2.0, 0.0, 0.0], dtype=np.float32)

        assert cosine_similarity(a, a * 5.0) == pytest.approx(1.0)
        assert cosine_similarity(a, b) == pytest.approx(0.0)
        assert cosine_similarity(a, c) == pytest.approx(-1.0)

        with pytest.raises(ValueError, match="matching dimensions"):
            cosine_similarity(a, np.array([1.0, 0.0], dtype=np.float32))


class TestVoiceRegistry:
    def test_creates_sequential_voices_and_updates_centroid_incrementally(self) -> None:
        registry = VoiceRegistry(similarity_threshold=0.75)

        v1_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        v1_b = np.array([0.9, 0.2, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        v3 = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        m1 = registry.identify_or_create(v1_a, duration_s=2.0)
        assert m1.voice_id == "Voz 1"
        assert m1.speaker_name == "Voz 1"
        assert m1.is_new_voice is True
        assert m1.similarity is None
        assert m1.sample_count == 1

        m2 = registry.identify_or_create(v1_b, duration_s=1.5)
        assert m2.voice_id == "Voz 1"
        assert m2.is_new_voice is False
        assert m2.similarity is not None and m2.similarity >= 0.75
        assert m2.sample_count == 2

        expected_centroid = normalize_embedding(
            normalize_embedding(v1_a) + normalize_embedding(v1_b)
        )
        profile1 = registry.get_voice("Voz 1")
        assert profile1 is not None
        assert profile1.sample_count == 2
        assert profile1.total_speech_s == pytest.approx(3.5)
        assert np.allclose(profile1.centroid, expected_centroid, atol=1e-5)

        m3 = registry.identify_or_create(v2, duration_s=2.5)
        assert m3.voice_id == "Voz 2"
        assert m3.is_new_voice is True
        assert m3.similarity is not None and m3.similarity < 0.75

        m4 = registry.identify_or_create(v3, duration_s=1.5)
        assert m4 is not None
        assert m4.voice_id == "Voz 3"
        assert m4.is_new_voice is True
        assert len(registry) == 3

    def test_configurable_threshold_controls_merge_vs_split(self) -> None:
        base = np.array([1.0, 0.0], dtype=np.float32)
        # cos(theta) = 0.75
        borderline = np.array([0.75, float(np.sqrt(1.0 - 0.75**2))], dtype=np.float32)

        strict = VoiceRegistry(similarity_threshold=0.80)
        strict.identify_or_create(base)
        res_strict = strict.identify_or_create(borderline)
        assert res_strict.is_new_voice is True
        assert res_strict.voice_id == "Voz 2"

        relaxed = VoiceRegistry(similarity_threshold=0.70)
        relaxed.identify_or_create(base)
        res_relaxed = relaxed.identify_or_create(borderline)
        assert res_relaxed.is_new_voice is False
        assert res_relaxed.voice_id == "Voz 1"

        relaxed.set_similarity_threshold(0.80)
        assert relaxed.similarity_threshold == 0.80

    def test_zero_threshold_merges_orthogonal_vectors_into_unit_centroid(self) -> None:
        registry = VoiceRegistry(similarity_threshold=0.0)
        registry.identify_or_create(np.array([1.0, 0.0], dtype=np.float32))
        match = registry.identify_or_create(np.array([0.0, 1.0], dtype=np.float32))
        assert match.voice_id == "Voz 1"
        profile = registry.get_voice("Voz 1")
        assert profile is not None
        assert np.isfinite(profile.centroid).all()
        assert np.linalg.norm(profile.centroid) == pytest.approx(1.0)

    def test_enroll_voice_preserves_centroid_and_supports_renaming(self) -> None:
        registry = VoiceRegistry(similarity_threshold=0.75)
        vec = np.array([1.0, 0.2, 0.0], dtype=np.float32)
        registry.identify_or_create(vec, duration_s=3.0)
        before = registry.get_voice("Voz 1")
        assert before is not None

        enrolled, prev_name = registry.enroll_voice("Voz 1", "  Ana  ")
        assert prev_name == "Voz 1"
        assert enrolled.voice_id == "Voz 1"
        assert enrolled.display_name == "Ana"
        assert enrolled.speaker_name == "Ana"
        assert enrolled.is_enrolled is True
        assert enrolled.sample_count == before.sample_count
        assert enrolled.total_speech_s == pytest.approx(before.total_speech_s)
        assert np.allclose(enrolled.centroid, before.centroid)

        # Future match returns enrolled name
        future_match = registry.identify_or_create(vec, duration_s=2.0)
        assert future_match is not None
        assert future_match.voice_id == "Voz 1"
        assert future_match.speaker_name == "Ana"
        assert future_match.is_enrolled is True
        assert future_match.sample_count == 2

        # Second rename returns previous enrolled name
        renamed, prev_name_2 = registry.enroll_voice("Voz 1", "Ana Silva")
        assert prev_name_2 == "Ana"
        assert renamed.speaker_name == "Ana Silva"

        with pytest.raises(VoiceNotFoundError):
            registry.enroll_voice("Voz 99", "Pedro")
        with pytest.raises(ValueError):
            registry.enroll_voice("Voz 1", "   ")

    def test_export_load_profiles_and_avoid_id_collisions(self) -> None:
        source = VoiceRegistry(similarity_threshold=0.75)
        source.identify_or_create(np.array([1.0, 0.0, 0.0], dtype=np.float32), duration_s=2.0)
        source.identify_or_create(np.array([0.0, 1.0, 0.0], dtype=np.float32), duration_s=2.0)
        source.identify_or_create(np.array([0.0, 0.0, 1.0], dtype=np.float32), duration_s=4.0)
        source.enroll_voice("Voz 1", "João")

        exported = source.export_profiles()
        # Simulate loading only Voz 1 and Voz 3 (gap at Voz 2)
        subset = [exported[0], exported[2]]

        target = VoiceRegistry(similarity_threshold=0.75)
        target.load_profiles(subset)
        assert len(target) == 2
        assert target.get_voice("Voz 1") is not None
        assert target.get_voice("Voz 1").speaker_name == "João"  # type: ignore[union-attr]

        # Next created voice must be Voz 4 (no collision with Voz 1 or Voz 3)
        new_match = target.identify_or_create(np.array([0.0, 1.0, 0.0], dtype=np.float32))
        assert new_match.voice_id == "Voz 4"
        assert new_match.is_new_voice is True

        target.reset()
        assert len(target) == 0
        first_after_reset = target.identify_or_create(np.array([1.0, 0.0, 0.0], dtype=np.float32))
        assert first_after_reset is not None
        assert first_after_reset.voice_id == "Voz 1"

    def test_short_segments_never_create_new_voices_or_drift_centroids(self) -> None:
        registry = VoiceRegistry()
        assert registry.similarity_threshold == 0.55
        assert registry.min_new_voice_duration_s == 1.5
        assert registry.short_segment_similarity_threshold == 0.35

        v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        # Empty registry + short segment returns None without creating a spurious voice
        assert registry.identify_or_create(v1, duration_s=0.8) is None
        assert len(registry) == 0

        # Establish Voz 1 and Voz 2 with full-length segments
        m1 = registry.identify_or_create(v1, duration_s=2.0)
        assert m1 is not None and m1.voice_id == "Voz 1" and m1.centroid_updated is True
        m2 = registry.identify_or_create(v2, duration_s=2.5)
        assert m2 is not None and m2.voice_id == "Voz 2" and m2.centroid_updated is True

        v1_before = registry.get_voice("Voz 1")
        v2_before = registry.get_voice("Voz 2")
        assert v1_before is not None and v2_before is not None

        # 1. Short segment above main threshold matches Voz 1 without updating centroid/sample_count
        above_thresh = np.array([0.8, 0.6, 0.0], dtype=np.float32)  # cos(v1) = 0.8 >= 0.55
        short_high = registry.identify_or_create(above_thresh, duration_s=0.9)
        assert short_high is not None
        assert short_high.voice_id == "Voz 1"
        assert short_high.is_new_voice is False
        assert short_high.centroid_updated is False
        assert short_high.sample_count == 1
        v1_after_high = registry.get_voice("Voz 1")
        assert v1_after_high is not None
        assert np.allclose(v1_after_high.centroid, v1_before.centroid)
        assert v1_after_high.sample_count == 1
        assert v1_after_high.total_speech_s == pytest.approx(2.9)

        # 2. Short segment between floor (0.35) and threshold (0.55) matches closest voice (Voz 2)
        mid_sim = np.array([0.0, 0.45, float(np.sqrt(1.0 - 0.45**2))], dtype=np.float32)
        short_mid = registry.identify_or_create(mid_sim, duration_s=1.0)
        assert short_mid is not None
        assert short_mid.voice_id == "Voz 2"
        assert short_mid.is_new_voice is False
        assert short_mid.centroid_updated is False
        assert short_mid.similarity == pytest.approx(0.45, abs=1e-4)
        v2_after_mid = registry.get_voice("Voz 2")
        assert v2_after_mid is not None
        assert np.allclose(v2_after_mid.centroid, v2_before.centroid)
        assert v2_after_mid.sample_count == 1
        assert v2_after_mid.total_speech_s == pytest.approx(3.5)

        # 3. Short segment below floor (< 0.35) falls back to last active voice (Voz 2)
        orthogonal = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        short_low = registry.identify_or_create(orthogonal, duration_s=0.7)
        assert short_low is not None
        assert short_low.voice_id == "Voz 2"
        assert short_low.is_new_voice is False
        assert short_low.centroid_updated is False
        assert short_low.similarity == pytest.approx(0.0, abs=1e-4)
        assert len(registry) == 2
        v2_after_low = registry.get_voice("Voz 2")
        assert v2_after_low is not None
        assert np.allclose(v2_after_low.centroid, v2_before.centroid)
        assert v2_after_low.sample_count == 1
        assert v2_after_low.total_speech_s == pytest.approx(4.2)

    def test_merge_voices_combines_profiles_redirects_last_voice_and_validates(self) -> None:
        registry = VoiceRegistry(similarity_threshold=0.75)
        v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        registry.identify_or_create(v1, duration_s=2.0)
        registry.identify_or_create(v2, duration_s=3.0)
        registry.enroll_voice("Voz 2", "Carlos")

        # Merge Voz 2 (last active, enrolled) into Voz 1 (unnamed)
        merged = registry.merge_voices("Voz 2", "Voz 1")
        assert merged.voice_id == "Voz 1"
        assert merged.display_name == "Carlos"
        assert merged.sample_count == 2
        assert merged.total_speech_s == pytest.approx(5.0)
        expected = normalize_embedding(v1 + v2)
        assert np.allclose(merged.centroid, expected, atol=1e-5)
        assert registry.get_voice("Voz 2") is None
        assert len(registry) == 1

        # Last active voice was redirected from Voz 2 to Voz 1, so low-sim short segment hits Voz 1
        short_fallback = registry.identify_or_create(
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
            duration_s=0.6,
        )
        assert short_fallback is not None
        assert short_fallback.voice_id == "Voz 1"
        assert short_fallback.speaker_name == "Carlos"

        with pytest.raises(ValueError, match="into itself"):
            registry.merge_voices("Voz 1", "Voz 1")
        with pytest.raises(VoiceNotFoundError):
            registry.merge_voices("Voz 99", "Voz 1")
        with pytest.raises(VoiceNotFoundError):
            registry.merge_voices("Voz 1", "Voz 99")
