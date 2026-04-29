"""Unit tests for SpeakerProfile dataclass and update_centroid method."""

import numpy as np
import pytest

from TranscriptGenerator.speaker_profile import SpeakerProfile


def _make_profile(
    embedding: np.ndarray | None = None,
    segment_count: int = 0,
) -> SpeakerProfile:
    """Helper to create a SpeakerProfile with sensible defaults."""
    if embedding is None:
        embedding = np.zeros(256, dtype=np.float64)
    return SpeakerProfile(
        speaker_label="SPEAKER_00",
        character_id="char01",
        display_name="Speaker 1",
        order=1,
        centroid_embedding=embedding,
        segment_count=segment_count,
        total_duration_s=0.0,
    )


class TestSpeakerProfileFields:
    """Verify dataclass fields and defaults."""

    def test_required_fields(self):
        emb = np.zeros(256)
        profile = SpeakerProfile(
            speaker_label="SPEAKER_00",
            character_id="char01",
            display_name="Speaker 1",
            order=1,
            centroid_embedding=emb,
        )
        assert profile.speaker_label == "SPEAKER_00"
        assert profile.character_id == "char01"
        assert profile.display_name == "Speaker 1"
        assert profile.order == 1
        np.testing.assert_array_equal(profile.centroid_embedding, emb)

    def test_default_segment_count(self):
        profile = _make_profile()
        assert profile.segment_count == 0

    def test_default_total_duration(self):
        profile = _make_profile()
        assert profile.total_duration_s == 0.0


class TestUpdateCentroid:
    """Verify incremental centroid update logic."""

    def test_first_update_replaces_zero_centroid(self):
        """When segment_count is 0, the new embedding becomes the centroid."""
        profile = _make_profile()
        new_emb = np.ones(256)
        profile.update_centroid(new_emb)

        np.testing.assert_array_almost_equal(profile.centroid_embedding, new_emb)
        assert profile.segment_count == 1

    def test_second_update_averages(self):
        """After two updates the centroid should be the mean of both embeddings."""
        emb1 = np.full(256, 2.0)
        emb2 = np.full(256, 4.0)

        profile = _make_profile()
        profile.update_centroid(emb1)
        profile.update_centroid(emb2)

        expected = np.full(256, 3.0)
        np.testing.assert_array_almost_equal(profile.centroid_embedding, expected)
        assert profile.segment_count == 2

    def test_multiple_updates_running_mean(self):
        """Verify the running mean over several updates."""
        rng = np.random.default_rng(42)
        embeddings = [rng.standard_normal(256) for _ in range(10)]

        profile = _make_profile()
        for emb in embeddings:
            profile.update_centroid(emb)

        expected = np.mean(embeddings, axis=0)
        np.testing.assert_array_almost_equal(
            profile.centroid_embedding, expected, decimal=10
        )
        assert profile.segment_count == 10

    def test_update_does_not_modify_input(self):
        """The caller's embedding array should not be mutated."""
        profile = _make_profile(embedding=np.ones(256), segment_count=1)
        new_emb = np.full(256, 3.0)
        original = new_emb.copy()

        profile.update_centroid(new_emb)

        np.testing.assert_array_equal(new_emb, original)

    def test_segment_count_increments_each_call(self):
        profile = _make_profile()
        for i in range(5):
            profile.update_centroid(np.zeros(256))
            assert profile.segment_count == i + 1

    def test_incremental_mean_formula(self):
        """Directly verify the formula: new = (old * n + emb) / (n + 1)."""
        old_centroid = np.array([1.0, 2.0, 3.0])
        new_emb = np.array([4.0, 5.0, 6.0])
        n = 3

        profile = SpeakerProfile(
            speaker_label="SPEAKER_01",
            character_id="char02",
            display_name="Speaker 2",
            order=2,
            centroid_embedding=old_centroid.copy(),
            segment_count=n,
        )
        profile.update_centroid(new_emb)

        expected = (old_centroid * n + new_emb) / (n + 1)
        np.testing.assert_array_almost_equal(profile.centroid_embedding, expected)
        assert profile.segment_count == n + 1
