"""Speaker profile dataclass for tracking detected speakers.

Maintains per-speaker state including centroid embedding (256-dim),
segment count, total duration, and ecosystem character ID mapping.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SpeakerProfile:
    """Profile for a single detected speaker.

    Attributes:
        speaker_label: pyannote internal label, e.g. ``"SPEAKER_00"``.
        character_id: Ecosystem character ID, e.g. ``"char01"``.
        display_name: Human-readable name, e.g. ``"Speaker 1"``.
        order: Detection order (1-based).
        centroid_embedding: Running centroid of 256-dim speaker embeddings.
        segment_count: Number of segments attributed to this speaker.
        total_duration_s: Cumulative speech duration in seconds.
    """

    speaker_label: str
    character_id: str
    display_name: str
    order: int
    centroid_embedding: np.ndarray
    segment_count: int = 0
    total_duration_s: float = 0.0

    def update_centroid(self, new_embedding: np.ndarray) -> None:
        """Incrementally update the centroid with a new embedding.

        Uses the incremental mean formula::

            new_centroid = (old_centroid * n + new_embedding) / (n + 1)

        where *n* is the current ``segment_count``.  After the update,
        ``segment_count`` is incremented by 1.
        """
        n = self.segment_count
        self.centroid_embedding = (self.centroid_embedding * n + new_embedding) / (n + 1)
        self.segment_count += 1
