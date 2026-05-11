"""Segment merger that aligns transcription and diarization results.

Merges word-level timestamps from the transcription engine with
speaker-labelled segments from the diarization engine to produce
LineSegment and PauseSegment objects.
"""

from __future__ import annotations

from TranscriptGenerator.models import (
    DiarizationResult,
    LineSegment,
    OverlapRegion,
    PauseSegment,
    WordTimestamp,
)

_PAUSE_GAP_THRESHOLD_S = 1.0


class SegmentMerger:
    """Aligns word timestamps with diarization segments to produce line/pause segments."""

    def merge(
        self,
        words: list[WordTimestamp],
        diarization: DiarizationResult,
    ) -> list[LineSegment | PauseSegment]:
        """Merge word-level timestamps with diarization to produce segments.

        Algorithm:
        1. For each diarized segment, collect words whose midpoint falls
           within the segment's time range.
        2. Concatenate words into segment text preserving chronological order.
        3. Handle overlap regions by splitting into paired LineSegments.
        4. Sort all LineSegments by start time.
        5. Insert PauseSegments for silence gaps >= 1s between consecutive segments.
        """
        line_segments = self._build_line_segments(words, diarization)
        line_segments.sort(key=lambda seg: seg.start_s)
        return self._insert_pauses(line_segments)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_line_segments(
        self,
        words: list[WordTimestamp],
        diarization: DiarizationResult,
    ) -> list[LineSegment]:
        """Build LineSegments from diarized segments and words."""
        line_segments: list[LineSegment] = []

        for dseg in diarization.segments:
            # Check if this diarized segment overlaps with any overlap region
            overlap_region = self._find_overlap_region(dseg, diarization.overlap_regions)

            # Collect words whose midpoint falls within this segment
            seg_words = self._collect_words(words, dseg.start_s, dseg.end_s)

            if overlap_region is not None:
                # Create paired LineSegments for the overlap
                paired = self._create_overlap_segments(
                    seg_words, dseg, overlap_region
                )
                line_segments.extend(paired)
            else:
                # Normal (non-overlapping) segment
                if seg_words:
                    text = " ".join(w.word.strip() for w in seg_words)
                    confidence = sum(w.confidence for w in seg_words) / len(seg_words)
                else:
                    text = ""
                    confidence = 0.0

                line_segments.append(
                    LineSegment(
                        speaker_label=dseg.speaker_label,
                        text=text,
                        start_s=dseg.start_s,
                        end_s=dseg.end_s,
                        words=list(seg_words),
                        confidence=confidence,
                    )
                )

        return line_segments

    @staticmethod
    def _collect_words(
        words: list[WordTimestamp],
        start_s: float,
        end_s: float,
    ) -> list[WordTimestamp]:
        """Return words whose midpoint falls within [start_s, end_s]."""
        result: list[WordTimestamp] = []
        for w in words:
            midpoint = (w.start_s + w.end_s) / 2.0
            if start_s <= midpoint <= end_s:
                result.append(w)
        return result

    @staticmethod
    def _find_overlap_region(
        dseg: object,
        overlap_regions: list[OverlapRegion],
    ) -> OverlapRegion | None:
        """Check if a diarized segment overlaps with any OverlapRegion."""
        for region in overlap_regions:
            # Overlap exists if the segment and region share any time
            if dseg.start_s < region.end_s and dseg.end_s > region.start_s:
                return region
        return None

    def _create_overlap_segments(
        self,
        seg_words: list[WordTimestamp],
        dseg: object,
        overlap_region: OverlapRegion,
    ) -> list[LineSegment]:
        """Create paired LineSegments for an overlapping region.

        For each pair of speakers in the overlap region, create two
        LineSegments with is_overlapping=True and cross-referenced
        overlap_with labels.
        """
        speakers = overlap_region.speakers
        if len(speakers) < 2:
            # Degenerate case: not enough speakers for a real overlap
            text = " ".join(w.word.strip() for w in seg_words)
            confidence = (
                sum(w.confidence for w in seg_words) / len(seg_words)
                if seg_words
                else 0.0
            )
            return [
                LineSegment(
                    speaker_label=dseg.speaker_label,
                    text=text,
                    start_s=dseg.start_s,
                    end_s=dseg.end_s,
                    words=list(seg_words),
                    confidence=confidence,
                )
            ]

        # Build one LineSegment per speaker in the overlap
        text = " ".join(w.word.strip() for w in seg_words)
        confidence = (
            sum(w.confidence for w in seg_words) / len(seg_words)
            if seg_words
            else 0.0
        )

        segments: list[LineSegment] = []
        for i, speaker in enumerate(speakers[:2]):
            other_speaker = speakers[1] if i == 0 else speakers[0]
            segments.append(
                LineSegment(
                    speaker_label=speaker,
                    text=text,
                    start_s=dseg.start_s,
                    end_s=dseg.end_s,
                    words=list(seg_words),
                    confidence=confidence,
                    overlap_with=other_speaker,
                    is_overlapping=True,
                )
            )

        return segments

    @staticmethod
    def _insert_pauses(
        sorted_segments: list[LineSegment],
    ) -> list[LineSegment | PauseSegment]:
        """Insert PauseSegments for gaps >= 1s between consecutive LineSegments."""
        if not sorted_segments:
            return []

        result: list[LineSegment | PauseSegment] = [sorted_segments[0]]

        for i in range(1, len(sorted_segments)):
            prev = sorted_segments[i - 1]
            curr = sorted_segments[i]
            gap = curr.start_s - prev.end_s

            if gap >= _PAUSE_GAP_THRESHOLD_S:
                result.append(
                    PauseSegment(
                        start_s=prev.end_s,
                        end_s=curr.start_s,
                        duration_s=gap,
                    )
                )

            result.append(curr)

        return result
