"""Tests for TranscriptGenerator.segment_merger — word/diarization alignment logic."""

import pytest

from TranscriptGenerator.models import (
    DiarizationResult,
    DiarizedSegment,
    LineSegment,
    OverlapRegion,
    PauseSegment,
    WordTimestamp,
)
from TranscriptGenerator.segment_merger import SegmentMerger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_word(word: str, start: float, end: float, confidence: float = 0.9) -> WordTimestamp:
    return WordTimestamp(word=word, start_s=start, end_s=end, confidence=confidence)


def _line_segments(result: list) -> list[LineSegment]:
    return [s for s in result if isinstance(s, LineSegment)]


def _pause_segments(result: list) -> list[PauseSegment]:
    return [s for s in result if isinstance(s, PauseSegment)]


# ---------------------------------------------------------------------------
# Basic merging
# ---------------------------------------------------------------------------

class TestBasicMerging:
    """Tests for basic word-to-segment alignment."""

    def test_single_segment_single_word(self):
        merger = SegmentMerger()
        words = [_make_word("hello", 0.5, 1.0)]
        diarization = DiarizationResult(
            segments=[DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=2.0)],
            speaker_count=1,
        )
        result = merger.merge(words, diarization)
        lines = _line_segments(result)
        assert len(lines) == 1
        assert lines[0].text == "hello"
        assert lines[0].speaker_label == "SPEAKER_00"

    def test_multiple_words_in_one_segment(self):
        merger = SegmentMerger()
        words = [
            _make_word("hello", 0.5, 1.0),
            _make_word("world", 1.2, 1.8),
        ]
        diarization = DiarizationResult(
            segments=[DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=3.0)],
            speaker_count=1,
        )
        result = merger.merge(words, diarization)
        lines = _line_segments(result)
        assert len(lines) == 1
        assert lines[0].text == "hello world"

    def test_word_midpoint_determines_assignment(self):
        """A word is assigned to a segment if its midpoint falls within the segment."""
        merger = SegmentMerger()
        # Word midpoint = (0.8 + 1.2) / 2 = 1.0 — inside [0.0, 1.5]
        words = [_make_word("inside", 0.8, 1.2)]
        diarization = DiarizationResult(
            segments=[DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=1.5)],
            speaker_count=1,
        )
        result = merger.merge(words, diarization)
        lines = _line_segments(result)
        assert len(lines) == 1
        assert lines[0].text == "inside"

    def test_word_midpoint_outside_segment_excluded(self):
        """A word whose midpoint is outside the segment is not included."""
        merger = SegmentMerger()
        # Word midpoint = (1.6 + 2.0) / 2 = 1.8 — outside [0.0, 1.0]
        words = [_make_word("outside", 1.6, 2.0)]
        diarization = DiarizationResult(
            segments=[DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=1.0)],
            speaker_count=1,
        )
        result = merger.merge(words, diarization)
        lines = _line_segments(result)
        assert len(lines) == 1
        assert lines[0].text == ""

    def test_empty_words_produces_empty_text(self):
        merger = SegmentMerger()
        diarization = DiarizationResult(
            segments=[DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=2.0)],
            speaker_count=1,
        )
        result = merger.merge([], diarization)
        lines = _line_segments(result)
        assert len(lines) == 1
        assert lines[0].text == ""
        assert lines[0].confidence == 0.0

    def test_empty_diarization_produces_empty_result(self):
        merger = SegmentMerger()
        words = [_make_word("hello", 0.5, 1.0)]
        diarization = DiarizationResult(segments=[], speaker_count=0)
        result = merger.merge(words, diarization)
        assert result == []


# ---------------------------------------------------------------------------
# Speaker boundaries
# ---------------------------------------------------------------------------

class TestSpeakerBoundaries:
    """Tests for splitting at speaker boundaries."""

    def test_two_speakers_produce_two_segments(self):
        merger = SegmentMerger()
        words = [
            _make_word("hello", 0.5, 1.0),
            _make_word("hi", 3.0, 3.5),
        ]
        diarization = DiarizationResult(
            segments=[
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=2.0),
                DiarizedSegment(speaker_label="SPEAKER_01", start_s=2.5, end_s=4.0),
            ],
            speaker_count=2,
        )
        result = merger.merge(words, diarization)
        lines = _line_segments(result)
        assert len(lines) == 2
        assert lines[0].speaker_label == "SPEAKER_00"
        assert lines[0].text == "hello"
        assert lines[1].speaker_label == "SPEAKER_01"
        assert lines[1].text == "hi"

    def test_same_speaker_consecutive_segments(self):
        """Consecutive segments from the same speaker remain separate LineSegments."""
        merger = SegmentMerger()
        words = [
            _make_word("first", 0.5, 1.0),
            _make_word("second", 1.5, 2.0),
        ]
        diarization = DiarizationResult(
            segments=[
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=1.2),
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=1.3, end_s=2.5),
            ],
            speaker_count=1,
        )
        result = merger.merge(words, diarization)
        lines = _line_segments(result)
        assert len(lines) == 2


# ---------------------------------------------------------------------------
# Confidence calculation
# ---------------------------------------------------------------------------

class TestConfidence:
    """Tests for mean confidence calculation."""

    def test_confidence_is_mean_of_word_confidences(self):
        merger = SegmentMerger()
        words = [
            _make_word("hello", 0.5, 1.0, confidence=0.8),
            _make_word("world", 1.2, 1.8, confidence=0.6),
        ]
        diarization = DiarizationResult(
            segments=[DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=3.0)],
            speaker_count=1,
        )
        result = merger.merge(words, diarization)
        lines = _line_segments(result)
        assert lines[0].confidence == pytest.approx(0.7)

    def test_confidence_zero_when_no_words(self):
        merger = SegmentMerger()
        diarization = DiarizationResult(
            segments=[DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=1.0)],
            speaker_count=1,
        )
        result = merger.merge([], diarization)
        lines = _line_segments(result)
        assert lines[0].confidence == 0.0


# ---------------------------------------------------------------------------
# Pause insertion
# ---------------------------------------------------------------------------

class TestPauseInsertion:
    """Tests for PauseSegment insertion between LineSegments."""

    def test_pause_inserted_for_gap_gte_1s(self):
        merger = SegmentMerger()
        words = [
            _make_word("hello", 0.5, 1.0),
            _make_word("world", 3.5, 4.0),
        ]
        diarization = DiarizationResult(
            segments=[
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=2.0),
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=3.0, end_s=5.0),
            ],
            speaker_count=1,
        )
        result = merger.merge(words, diarization)
        pauses = _pause_segments(result)
        assert len(pauses) == 1
        assert pauses[0].start_s == 2.0
        assert pauses[0].end_s == 3.0
        assert pauses[0].duration_s == pytest.approx(1.0)

    def test_no_pause_for_gap_less_than_1s(self):
        merger = SegmentMerger()
        words = [
            _make_word("hello", 0.5, 1.0),
            _make_word("world", 2.2, 2.8),
        ]
        diarization = DiarizationResult(
            segments=[
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=2.0),
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=2.1, end_s=3.0),
            ],
            speaker_count=1,
        )
        result = merger.merge(words, diarization)
        pauses = _pause_segments(result)
        assert len(pauses) == 0

    def test_pause_subtype_short(self):
        """Gaps < 3s produce pause_subtype 'pause'."""
        merger = SegmentMerger()
        words = [
            _make_word("a", 0.5, 1.0),
            _make_word("b", 4.5, 5.0),
        ]
        diarization = DiarizationResult(
            segments=[
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=2.0),
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=4.0, end_s=6.0),
            ],
            speaker_count=1,
        )
        result = merger.merge(words, diarization)
        pauses = _pause_segments(result)
        assert len(pauses) == 1
        assert pauses[0].pause_subtype == "pause"

    def test_pause_subtype_long(self):
        """Gaps >= 3s produce pause_subtype 'long-pause'."""
        merger = SegmentMerger()
        words = [
            _make_word("a", 0.5, 1.0),
            _make_word("b", 6.5, 7.0),
        ]
        diarization = DiarizationResult(
            segments=[
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=2.0),
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=5.0, end_s=8.0),
            ],
            speaker_count=1,
        )
        result = merger.merge(words, diarization)
        pauses = _pause_segments(result)
        assert len(pauses) == 1
        assert pauses[0].pause_subtype == "long-pause"

    def test_pause_exactly_at_boundary_3s(self):
        """A gap of exactly 3.0s produces 'long-pause'."""
        merger = SegmentMerger()
        words = [
            _make_word("a", 0.5, 1.0),
            _make_word("b", 6.0, 6.5),
        ]
        diarization = DiarizationResult(
            segments=[
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=2.0),
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=5.0, end_s=7.0),
            ],
            speaker_count=1,
        )
        result = merger.merge(words, diarization)
        pauses = _pause_segments(result)
        assert len(pauses) == 1
        assert pauses[0].duration_s == pytest.approx(3.0)
        assert pauses[0].pause_subtype == "long-pause"


# ---------------------------------------------------------------------------
# Overlap handling
# ---------------------------------------------------------------------------

class TestOverlapHandling:
    """Tests for overlap detection and paired segment creation."""

    def test_overlap_produces_two_line_segments(self):
        merger = SegmentMerger()
        words = [_make_word("overlap", 1.0, 1.5)]
        diarization = DiarizationResult(
            segments=[
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.5, end_s=2.0),
            ],
            speaker_count=2,
            overlap_regions=[
                OverlapRegion(
                    speakers=["SPEAKER_00", "SPEAKER_01"],
                    start_s=0.5,
                    end_s=2.0,
                ),
            ],
        )
        result = merger.merge(words, diarization)
        lines = _line_segments(result)
        assert len(lines) == 2

    def test_overlap_segments_have_correct_speakers(self):
        merger = SegmentMerger()
        words = [_make_word("overlap", 1.0, 1.5)]
        diarization = DiarizationResult(
            segments=[
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.5, end_s=2.0),
            ],
            speaker_count=2,
            overlap_regions=[
                OverlapRegion(
                    speakers=["SPEAKER_00", "SPEAKER_01"],
                    start_s=0.5,
                    end_s=2.0,
                ),
            ],
        )
        result = merger.merge(words, diarization)
        lines = _line_segments(result)
        labels = {line.speaker_label for line in lines}
        assert labels == {"SPEAKER_00", "SPEAKER_01"}

    def test_overlap_segments_marked_correctly(self):
        merger = SegmentMerger()
        words = [_make_word("overlap", 1.0, 1.5)]
        diarization = DiarizationResult(
            segments=[
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.5, end_s=2.0),
            ],
            speaker_count=2,
            overlap_regions=[
                OverlapRegion(
                    speakers=["SPEAKER_00", "SPEAKER_01"],
                    start_s=0.5,
                    end_s=2.0,
                ),
            ],
        )
        result = merger.merge(words, diarization)
        lines = _line_segments(result)
        for line in lines:
            assert line.is_overlapping is True
            assert line.overlap_with is not None

    def test_overlap_cross_references(self):
        """Each overlapping segment's overlap_with points to the other speaker."""
        merger = SegmentMerger()
        words = [_make_word("overlap", 1.0, 1.5)]
        diarization = DiarizationResult(
            segments=[
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.5, end_s=2.0),
            ],
            speaker_count=2,
            overlap_regions=[
                OverlapRegion(
                    speakers=["SPEAKER_00", "SPEAKER_01"],
                    start_s=0.5,
                    end_s=2.0,
                ),
            ],
        )
        result = merger.merge(words, diarization)
        lines = _line_segments(result)
        spk00 = [l for l in lines if l.speaker_label == "SPEAKER_00"][0]
        spk01 = [l for l in lines if l.speaker_label == "SPEAKER_01"][0]
        assert spk00.overlap_with == "SPEAKER_01"
        assert spk01.overlap_with == "SPEAKER_00"

    def test_non_overlapping_segments_not_marked(self):
        merger = SegmentMerger()
        words = [_make_word("hello", 0.5, 1.0)]
        diarization = DiarizationResult(
            segments=[DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=2.0)],
            speaker_count=1,
        )
        result = merger.merge(words, diarization)
        lines = _line_segments(result)
        assert lines[0].is_overlapping is False
        assert lines[0].overlap_with is None


# ---------------------------------------------------------------------------
# Chronological ordering
# ---------------------------------------------------------------------------

class TestChronologicalOrdering:
    """Tests for output ordering."""

    def test_output_sorted_by_start_time(self):
        merger = SegmentMerger()
        words = [
            _make_word("second", 3.0, 3.5),
            _make_word("first", 0.5, 1.0),
        ]
        diarization = DiarizationResult(
            segments=[
                DiarizedSegment(speaker_label="SPEAKER_01", start_s=2.5, end_s=4.0),
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=2.0),
            ],
            speaker_count=2,
        )
        result = merger.merge(words, diarization)
        lines = _line_segments(result)
        assert lines[0].start_s < lines[1].start_s

    def test_words_within_segment_preserve_order(self):
        merger = SegmentMerger()
        words = [
            _make_word("one", 0.5, 1.0),
            _make_word("two", 1.2, 1.8),
            _make_word("three", 2.0, 2.5),
        ]
        diarization = DiarizationResult(
            segments=[DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=3.0)],
            speaker_count=1,
        )
        result = merger.merge(words, diarization)
        lines = _line_segments(result)
        assert lines[0].text == "one two three"


# ---------------------------------------------------------------------------
# Integration-style test
# ---------------------------------------------------------------------------

class TestIntegration:
    """End-to-end merge scenarios."""

    def test_multi_speaker_with_pause_and_overlap(self):
        """Full scenario: two speakers, a pause, and an overlap region."""
        merger = SegmentMerger()
        words = [
            _make_word("hello", 0.5, 1.0, confidence=0.9),
            _make_word("there", 1.2, 1.6, confidence=0.85),
            # gap from 2.0 to 5.0 (3s pause)
            _make_word("hi", 5.2, 5.5, confidence=0.95),
            # overlap region
            _make_word("yes", 7.0, 7.3, confidence=0.8),
        ]
        diarization = DiarizationResult(
            segments=[
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=0.0, end_s=2.0),
                DiarizedSegment(speaker_label="SPEAKER_01", start_s=5.0, end_s=6.0),
                DiarizedSegment(speaker_label="SPEAKER_00", start_s=6.5, end_s=8.0),
            ],
            speaker_count=2,
            overlap_regions=[
                OverlapRegion(
                    speakers=["SPEAKER_00", "SPEAKER_01"],
                    start_s=6.5,
                    end_s=8.0,
                ),
            ],
        )
        result = merger.merge(words, diarization)

        lines = _line_segments(result)
        pauses = _pause_segments(result)

        # First segment: SPEAKER_00 with "hello there"
        assert lines[0].speaker_label == "SPEAKER_00"
        assert lines[0].text == "hello there"

        # Second segment: SPEAKER_01 with "hi"
        assert lines[1].speaker_label == "SPEAKER_01"
        assert lines[1].text == "hi"

        # Third and fourth: overlap pair for "yes"
        overlap_lines = [l for l in lines if l.is_overlapping]
        assert len(overlap_lines) == 2
        assert {l.speaker_label for l in overlap_lines} == {"SPEAKER_00", "SPEAKER_01"}

        # One pause between first segment (end 2.0) and second (start 5.0)
        assert len(pauses) == 1
        assert pauses[0].duration_s == pytest.approx(3.0)
        assert pauses[0].pause_subtype == "long-pause"
