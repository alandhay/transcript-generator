"""Unit tests for the DiarizationEngine class.

Since pyannote.audio may not be installed in the test environment,
these tests mock the pipeline to verify the engine's logic for
segment extraction, overlap detection, and speaker profile creation.
"""

from __future__ import annotations

from collections import OrderedDict
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from TranscriptGenerator.diarization_engine import (
    DiarizationEngine,
    DiarizationError,
)
from TranscriptGenerator.models import (
    DiarizationResult,
    DiarizedSegment,
    OverlapRegion,
)
from TranscriptGenerator.speaker_profile import SpeakerProfile


# ---------------------------------------------------------------------------
# Helpers — lightweight stand-ins for pyannote.core objects
# ---------------------------------------------------------------------------

class FakeSegment:
    """Mimics pyannote.core.Segment with start/end attributes."""

    def __init__(self, start: float, end: float) -> None:
        self.start = start
        self.end = end


class FakeAnnotation:
    """Mimics pyannote.core.Annotation for testing."""

    def __init__(self, tracks: list[tuple[FakeSegment, str]]) -> None:
        self._tracks = tracks

    def itertracks(self, yield_label: bool = False):
        for seg, label in self._tracks:
            if yield_label:
                yield seg, None, label
            else:
                yield seg, None

    def get_overlap(self):
        """Return a list of FakeSegments where multiple speakers overlap."""
        # Simple brute-force overlap detection for testing
        overlaps: list[FakeSegment] = []
        for i, (seg_i, label_i) in enumerate(self._tracks):
            for j, (seg_j, label_j) in enumerate(self._tracks):
                if j <= i:
                    continue
                if label_i == label_j:
                    continue
                overlap_start = max(seg_i.start, seg_j.start)
                overlap_end = min(seg_i.end, seg_j.end)
                if overlap_start < overlap_end:
                    overlaps.append(FakeSegment(overlap_start, overlap_end))
        return overlaps


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_engine_with_mock_pipeline(annotation: FakeAnnotation) -> DiarizationEngine:
    """Create a DiarizationEngine with a mocked pipeline that returns the given annotation."""
    engine = DiarizationEngine.__new__(DiarizationEngine)
    engine._last_result = None
    engine._speaker_order = OrderedDict()

    mock_pipeline = MagicMock()
    mock_pipeline.return_value = annotation
    engine._pipeline = mock_pipeline
    return engine


# ---------------------------------------------------------------------------
# Tests — __init__ / pipeline loading
# ---------------------------------------------------------------------------

class TestDiarizationEngineInit:
    """Tests for DiarizationEngine initialisation."""

    def test_init_without_pyannote_sets_pipeline_none(self) -> None:
        """When pyannote.audio is not importable, pipeline should be None."""
        with patch.dict("sys.modules", {"pyannote.audio": None, "pyannote": None}):
            engine = DiarizationEngine(auth_token=None)
        assert engine._pipeline is None

    def test_diarize_raises_when_pipeline_is_none(self) -> None:
        """diarize() should raise DiarizationError if pipeline failed to load."""
        engine = DiarizationEngine.__new__(DiarizationEngine)
        engine._pipeline = None
        engine._last_result = None
        engine._speaker_order = OrderedDict()

        audio = np.zeros(16000, dtype=np.float32)
        with pytest.raises(DiarizationError, match="not available"):
            engine.diarize(audio)


# ---------------------------------------------------------------------------
# Tests — diarize()
# ---------------------------------------------------------------------------

class TestDiarize:
    """Tests for the diarize() method."""

    def test_single_speaker(self) -> None:
        """A single speaker produces one segment and speaker_count=1."""
        annotation = FakeAnnotation([
            (FakeSegment(0.0, 3.5), "SPEAKER_00"),
        ])
        engine = _make_engine_with_mock_pipeline(annotation)

        audio = np.zeros(16000 * 4, dtype=np.float32)
        result = engine.diarize(audio)

        assert isinstance(result, DiarizationResult)
        assert result.speaker_count == 1
        assert len(result.segments) == 1
        assert result.segments[0].speaker_label == "SPEAKER_00"
        assert result.segments[0].start_s == 0.0
        assert result.segments[0].end_s == 3.5
        assert result.overlap_regions == []

    def test_two_speakers_no_overlap(self) -> None:
        """Two non-overlapping speakers produce correct segments and count."""
        annotation = FakeAnnotation([
            (FakeSegment(0.0, 2.0), "SPEAKER_00"),
            (FakeSegment(2.5, 5.0), "SPEAKER_01"),
            (FakeSegment(5.5, 7.0), "SPEAKER_00"),
        ])
        engine = _make_engine_with_mock_pipeline(annotation)

        audio = np.zeros(16000 * 8, dtype=np.float32)
        result = engine.diarize(audio)

        assert result.speaker_count == 2
        assert len(result.segments) == 3
        assert result.segments[0].speaker_label == "SPEAKER_00"
        assert result.segments[1].speaker_label == "SPEAKER_01"
        assert result.segments[2].speaker_label == "SPEAKER_00"
        assert result.overlap_regions == []

    def test_overlapping_speakers(self) -> None:
        """Overlapping segments produce overlap regions."""
        annotation = FakeAnnotation([
            (FakeSegment(0.0, 3.0), "SPEAKER_00"),
            (FakeSegment(2.0, 5.0), "SPEAKER_01"),
        ])
        engine = _make_engine_with_mock_pipeline(annotation)

        audio = np.zeros(16000 * 6, dtype=np.float32)
        result = engine.diarize(audio)

        assert result.speaker_count == 2
        assert len(result.overlap_regions) == 1
        overlap = result.overlap_regions[0]
        assert set(overlap.speakers) == {"SPEAKER_00", "SPEAKER_01"}
        assert overlap.start_s == pytest.approx(2.0)
        assert overlap.end_s == pytest.approx(3.0)

    def test_detection_order_is_preserved(self) -> None:
        """Speaker order should reflect first-appearance sequence."""
        annotation = FakeAnnotation([
            (FakeSegment(0.0, 1.0), "SPEAKER_02"),
            (FakeSegment(1.5, 2.5), "SPEAKER_00"),
            (FakeSegment(3.0, 4.0), "SPEAKER_02"),
        ])
        engine = _make_engine_with_mock_pipeline(annotation)

        audio = np.zeros(16000 * 5, dtype=np.float32)
        engine.diarize(audio)

        assert list(engine._speaker_order.keys()) == ["SPEAKER_02", "SPEAKER_00"]
        assert engine._speaker_order["SPEAKER_02"] == 1
        assert engine._speaker_order["SPEAKER_00"] == 2

    def test_empty_annotation(self) -> None:
        """An empty annotation produces zero segments and zero speakers."""
        annotation = FakeAnnotation([])
        engine = _make_engine_with_mock_pipeline(annotation)

        audio = np.zeros(16000, dtype=np.float32)
        result = engine.diarize(audio)

        assert result.speaker_count == 0
        assert result.segments == []
        assert result.overlap_regions == []


# ---------------------------------------------------------------------------
# Tests — get_speaker_profiles()
# ---------------------------------------------------------------------------

class TestGetSpeakerProfiles:
    """Tests for the get_speaker_profiles() method."""

    def test_profiles_match_detected_speakers(self) -> None:
        """One profile per unique speaker with correct attributes."""
        annotation = FakeAnnotation([
            (FakeSegment(0.0, 2.0), "SPEAKER_00"),
            (FakeSegment(2.5, 4.0), "SPEAKER_01"),
            (FakeSegment(4.5, 6.0), "SPEAKER_00"),
        ])
        engine = _make_engine_with_mock_pipeline(annotation)

        audio = np.zeros(16000 * 7, dtype=np.float32)
        engine.diarize(audio)

        profiles = engine.get_speaker_profiles()

        assert len(profiles) == 2

        p0 = profiles[0]
        assert p0.speaker_label == "SPEAKER_00"
        assert p0.character_id == "char01"
        assert p0.display_name == "Speaker 1"
        assert p0.order == 1
        assert p0.centroid_embedding.shape == (256,)
        np.testing.assert_array_equal(p0.centroid_embedding, np.zeros(256))

        p1 = profiles[1]
        assert p1.speaker_label == "SPEAKER_01"
        assert p1.character_id == "char02"
        assert p1.display_name == "Speaker 2"
        assert p1.order == 2

    def test_profiles_empty_before_diarization(self) -> None:
        """get_speaker_profiles() returns empty list before diarize() is called."""
        engine = DiarizationEngine.__new__(DiarizationEngine)
        engine._pipeline = None
        engine._last_result = None
        engine._speaker_order = OrderedDict()

        profiles = engine.get_speaker_profiles()
        assert profiles == []

    def test_profiles_character_ids_are_unique(self) -> None:
        """All character_ids must be unique across profiles."""
        annotation = FakeAnnotation([
            (FakeSegment(0.0, 1.0), "SPEAKER_00"),
            (FakeSegment(1.5, 2.5), "SPEAKER_01"),
            (FakeSegment(3.0, 4.0), "SPEAKER_02"),
        ])
        engine = _make_engine_with_mock_pipeline(annotation)

        audio = np.zeros(16000 * 5, dtype=np.float32)
        engine.diarize(audio)

        profiles = engine.get_speaker_profiles()
        char_ids = [p.character_id for p in profiles]
        assert len(char_ids) == len(set(char_ids))

    def test_profiles_speaker_labels_are_unique(self) -> None:
        """All speaker_labels must be unique across profiles."""
        annotation = FakeAnnotation([
            (FakeSegment(0.0, 1.0), "SPEAKER_00"),
            (FakeSegment(1.5, 2.5), "SPEAKER_01"),
        ])
        engine = _make_engine_with_mock_pipeline(annotation)

        audio = np.zeros(16000 * 3, dtype=np.float32)
        engine.diarize(audio)

        profiles = engine.get_speaker_profiles()
        labels = [p.speaker_label for p in profiles]
        assert len(labels) == len(set(labels))
