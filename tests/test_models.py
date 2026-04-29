"""Tests for TranscriptGenerator.models — internal data model dataclasses."""

from TranscriptGenerator.models import (
    DiarizationResult,
    DiarizedSegment,
    LineSegment,
    OverlapRegion,
    PauseSegment,
    WordTimestamp,
)


# ---------------------------------------------------------------------------
# WordTimestamp
# ---------------------------------------------------------------------------


class TestWordTimestamp:
    def test_basic_creation(self):
        wt = WordTimestamp(word="hello", start_s=0.0, end_s=0.5, confidence=0.95)
        assert wt.word == "hello"
        assert wt.start_s == 0.0
        assert wt.end_s == 0.5
        assert wt.confidence == 0.95

    def test_equality(self):
        a = WordTimestamp("hi", 1.0, 1.5, 0.9)
        b = WordTimestamp("hi", 1.0, 1.5, 0.9)
        assert a == b

    def test_different_words_not_equal(self):
        a = WordTimestamp("hi", 1.0, 1.5, 0.9)
        b = WordTimestamp("bye", 1.0, 1.5, 0.9)
        assert a != b


# ---------------------------------------------------------------------------
# LineSegment
# ---------------------------------------------------------------------------


class TestLineSegment:
    def test_basic_creation(self):
        seg = LineSegment(
            speaker_label="SPEAKER_00",
            text="hello world",
            start_s=0.0,
            end_s=1.5,
        )
        assert seg.speaker_label == "SPEAKER_00"
        assert seg.text == "hello world"
        assert seg.start_s == 0.0
        assert seg.end_s == 1.5
        assert seg.words == []
        assert seg.confidence == 0.0
        assert seg.overlap_with is None
        assert seg.is_overlapping is False

    def test_with_words(self):
        w1 = WordTimestamp("hello", 0.0, 0.5, 0.9)
        w2 = WordTimestamp("world", 0.6, 1.0, 0.85)
        seg = LineSegment(
            speaker_label="SPEAKER_01",
            text="hello world",
            start_s=0.0,
            end_s=1.0,
            words=[w1, w2],
            confidence=0.875,
        )
        assert len(seg.words) == 2
        assert seg.words[0].word == "hello"
        assert seg.words[1].word == "world"
        assert seg.confidence == 0.875

    def test_overlap_fields(self):
        seg = LineSegment(
            speaker_label="SPEAKER_00",
            text="overlapping speech",
            start_s=5.0,
            end_s=7.0,
            overlap_with="SPEAKER_01",
            is_overlapping=True,
        )
        assert seg.is_overlapping is True
        assert seg.overlap_with == "SPEAKER_01"

    def test_default_words_are_independent(self):
        """Each instance should get its own default list."""
        seg1 = LineSegment("SPEAKER_00", "a", 0.0, 1.0)
        seg2 = LineSegment("SPEAKER_00", "b", 1.0, 2.0)
        seg1.words.append(WordTimestamp("x", 0.0, 0.5, 1.0))
        assert len(seg2.words) == 0


# ---------------------------------------------------------------------------
# PauseSegment
# ---------------------------------------------------------------------------


class TestPauseSegment:
    def test_short_pause(self):
        p = PauseSegment(start_s=1.0, end_s=2.5, duration_s=1.5)
        assert p.pause_subtype == "pause"

    def test_long_pause(self):
        p = PauseSegment(start_s=1.0, end_s=5.0, duration_s=4.0)
        assert p.pause_subtype == "long-pause"

    def test_exactly_three_seconds_is_long_pause(self):
        p = PauseSegment(start_s=0.0, end_s=3.0, duration_s=3.0)
        assert p.pause_subtype == "long-pause"

    def test_just_under_three_seconds_is_pause(self):
        p = PauseSegment(start_s=0.0, end_s=2.99, duration_s=2.99)
        assert p.pause_subtype == "pause"

    def test_minimal_pause(self):
        p = PauseSegment(start_s=10.0, end_s=11.0, duration_s=1.0)
        assert p.pause_subtype == "pause"
        assert p.start_s == 10.0
        assert p.end_s == 11.0


# ---------------------------------------------------------------------------
# DiarizedSegment
# ---------------------------------------------------------------------------


class TestDiarizedSegment:
    def test_basic_creation(self):
        ds = DiarizedSegment(speaker_label="SPEAKER_02", start_s=0.0, end_s=5.0)
        assert ds.speaker_label == "SPEAKER_02"
        assert ds.start_s == 0.0
        assert ds.end_s == 5.0

    def test_equality(self):
        a = DiarizedSegment("SPEAKER_00", 1.0, 2.0)
        b = DiarizedSegment("SPEAKER_00", 1.0, 2.0)
        assert a == b


# ---------------------------------------------------------------------------
# OverlapRegion
# ---------------------------------------------------------------------------


class TestOverlapRegion:
    def test_basic_creation(self):
        region = OverlapRegion(
            speakers=["SPEAKER_00", "SPEAKER_01"],
            start_s=3.0,
            end_s=4.5,
        )
        assert region.speakers == ["SPEAKER_00", "SPEAKER_01"]
        assert region.start_s == 3.0
        assert region.end_s == 4.5

    def test_defaults(self):
        region = OverlapRegion()
        assert region.speakers == []
        assert region.start_s == 0.0
        assert region.end_s == 0.0

    def test_default_speakers_are_independent(self):
        r1 = OverlapRegion()
        r2 = OverlapRegion()
        r1.speakers.append("SPEAKER_00")
        assert len(r2.speakers) == 0


# ---------------------------------------------------------------------------
# DiarizationResult
# ---------------------------------------------------------------------------


class TestDiarizationResult:
    def test_defaults(self):
        result = DiarizationResult()
        assert result.segments == []
        assert result.speaker_count == 0
        assert result.overlap_regions == []

    def test_with_segments(self):
        segs = [
            DiarizedSegment("SPEAKER_00", 0.0, 2.0),
            DiarizedSegment("SPEAKER_01", 2.5, 5.0),
        ]
        overlaps = [
            OverlapRegion(["SPEAKER_00", "SPEAKER_01"], 1.8, 2.5),
        ]
        result = DiarizationResult(
            segments=segs,
            speaker_count=2,
            overlap_regions=overlaps,
        )
        assert len(result.segments) == 2
        assert result.speaker_count == 2
        assert len(result.overlap_regions) == 1
        assert result.overlap_regions[0].speakers == ["SPEAKER_00", "SPEAKER_01"]

    def test_default_lists_are_independent(self):
        r1 = DiarizationResult()
        r2 = DiarizationResult()
        r1.segments.append(DiarizedSegment("SPEAKER_00", 0.0, 1.0))
        assert len(r2.segments) == 0
