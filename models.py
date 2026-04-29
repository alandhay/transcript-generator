"""Internal data models for the transcription pipeline.

Defines WordTimestamp, LineSegment, PauseSegment, DiarizedSegment,
OverlapRegion, and DiarizationResult dataclasses used throughout
the system.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class WordTimestamp:
    """A single word with its time boundaries and recognition confidence."""

    word: str
    start_s: float
    end_s: float
    confidence: float


@dataclass
class LineSegment:
    """A continuous utterance by a single speaker.

    Attributes:
        speaker_label: pyannote speaker label, e.g. "SPEAKER_00".
        text: Verbatim transcription of the utterance.
        start_s: Segment start time in seconds.
        end_s: Segment end time in seconds.
        words: Constituent word-level timestamps.
        confidence: Mean word confidence for the segment.
        overlap_with: Other speaker's label when this segment overlaps.
        is_overlapping: True if this segment overlaps with another speaker.
    """

    speaker_label: str
    text: str
    start_s: float
    end_s: float
    words: list[WordTimestamp] = field(default_factory=list)
    confidence: float = 0.0
    overlap_with: str | None = None
    is_overlapping: bool = False


@dataclass
class PauseSegment:
    """A silence gap between utterances.

    Attributes:
        start_s: Pause start time in seconds.
        end_s: Pause end time in seconds.
        duration_s: Duration of the pause in seconds.
    """

    start_s: float
    end_s: float
    duration_s: float

    @property
    def pause_subtype(self) -> str:
        """Returns 'pause' for < 3s, 'long-pause' for >= 3s."""
        return "long-pause" if self.duration_s >= 3.0 else "pause"


@dataclass
class DiarizedSegment:
    """A speaker-attributed time region from the diarization pipeline."""

    speaker_label: str
    start_s: float
    end_s: float


@dataclass
class OverlapRegion:
    """A time region where multiple speakers are active simultaneously."""

    speakers: list[str] = field(default_factory=list)
    start_s: float = 0.0
    end_s: float = 0.0


@dataclass
class DiarizationResult:
    """Complete output from the diarization pipeline."""

    segments: list[DiarizedSegment] = field(default_factory=list)
    speaker_count: int = 0
    overlap_regions: list[OverlapRegion] = field(default_factory=list)
