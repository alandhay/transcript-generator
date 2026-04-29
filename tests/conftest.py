"""Shared Hypothesis strategies for TranscriptGenerator property-based tests.

Provides reusable strategies for generating test data across all property tests:
WordTimestamp, LineSegment, PauseSegment, DiarizedSegment, OverlapRegion,
DiarizationResult, SessionConfig, and SpeakerProfile instances.
"""

import numpy as np
from hypothesis import strategies as st

# ---------------------------------------------------------------------------
# Primitive strategies
# ---------------------------------------------------------------------------

speaker_labels = st.from_regex(r"SPEAKER_\d{2}", fullmatch=True)
"""Generates speaker labels like 'SPEAKER_00', 'SPEAKER_01', etc."""

confidence_scores = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)
"""Generates confidence scores in [0.0, 1.0]."""

positive_timestamps = st.floats(
    min_value=0.0, max_value=3600.0, allow_nan=False, allow_infinity=False
)
"""Generates timestamps in seconds, up to 1 hour."""


# ---------------------------------------------------------------------------
# WordTimestamp strategy
# ---------------------------------------------------------------------------

@st.composite
def word_timestamps(draw, min_start=0.0, max_end=3600.0):
    """Generates a single WordTimestamp-compatible dict.

    Returns a dict with keys: word, start_s, end_s, confidence.
    The actual dataclass import is deferred to test time.
    """
    start = draw(
        st.floats(min_value=min_start, max_value=max_end - 0.01,
                   allow_nan=False, allow_infinity=False)
    )
    duration = draw(
        st.floats(min_value=0.01, max_value=min(2.0, max_end - start),
                   allow_nan=False, allow_infinity=False)
    )
    end = start + duration
    word = draw(st.from_regex(r"[a-z]{1,12}", fullmatch=True))
    confidence = draw(confidence_scores)
    return {
        "word": word,
        "start_s": round(start, 3),
        "end_s": round(end, 3),
        "confidence": confidence,
    }


@st.composite
def sorted_word_timestamp_lists(draw, min_size=1, max_size=50):
    """Generates a chronologically sorted list of WordTimestamp-compatible dicts.

    Words are non-overlapping and in ascending time order.
    """
    n = draw(st.integers(min_value=min_size, max_value=max_size))
    words = []
    current_time = 0.0
    for _ in range(n):
        gap = draw(
            st.floats(min_value=0.0, max_value=1.0,
                       allow_nan=False, allow_infinity=False)
        )
        start = round(current_time + gap, 3)
        duration = draw(
            st.floats(min_value=0.01, max_value=1.0,
                       allow_nan=False, allow_infinity=False)
        )
        end = round(start + duration, 3)
        word = draw(st.from_regex(r"[a-z]{1,12}", fullmatch=True))
        confidence = draw(confidence_scores)
        words.append({
            "word": word,
            "start_s": start,
            "end_s": end,
            "confidence": confidence,
        })
        current_time = end
    return words


# ---------------------------------------------------------------------------
# DiarizedSegment strategy
# ---------------------------------------------------------------------------

@st.composite
def diarized_segments(draw, min_start=0.0, max_end=3600.0):
    """Generates a single DiarizedSegment-compatible dict."""
    start = draw(
        st.floats(min_value=min_start, max_value=max_end - 0.1,
                   allow_nan=False, allow_infinity=False)
    )
    duration = draw(
        st.floats(min_value=0.1, max_value=min(10.0, max_end - start),
                   allow_nan=False, allow_infinity=False)
    )
    end = round(start + duration, 3)
    label = draw(speaker_labels)
    return {
        "speaker_label": label,
        "start_s": round(start, 3),
        "end_s": end,
    }


# ---------------------------------------------------------------------------
# LineSegment strategy
# ---------------------------------------------------------------------------

@st.composite
def line_segments(draw):
    """Generates a single LineSegment-compatible dict."""
    start = draw(
        st.floats(min_value=0.0, max_value=3500.0,
                   allow_nan=False, allow_infinity=False)
    )
    duration = draw(
        st.floats(min_value=0.1, max_value=30.0,
                   allow_nan=False, allow_infinity=False)
    )
    end = round(start + duration, 3)
    label = draw(speaker_labels)
    text = draw(st.text(min_size=1, max_size=200, alphabet=st.characters(
        whitelist_categories=("L", "N", "Z"),
    )))
    confidence = draw(confidence_scores)
    return {
        "speaker_label": label,
        "text": text,
        "start_s": round(start, 3),
        "end_s": end,
        "words": [],
        "confidence": confidence,
        "overlap_with": None,
        "is_overlapping": False,
    }


# ---------------------------------------------------------------------------
# PauseSegment strategy
# ---------------------------------------------------------------------------

@st.composite
def pause_segments(draw):
    """Generates a single PauseSegment-compatible dict."""
    start = draw(
        st.floats(min_value=0.0, max_value=3500.0,
                   allow_nan=False, allow_infinity=False)
    )
    duration = draw(
        st.floats(min_value=1.0, max_value=30.0,
                   allow_nan=False, allow_infinity=False)
    )
    end = round(start + duration, 3)
    return {
        "start_s": round(start, 3),
        "end_s": end,
        "duration_s": round(duration, 3),
    }


# ---------------------------------------------------------------------------
# SessionConfig strategy
# ---------------------------------------------------------------------------

@st.composite
def valid_session_configs(draw):
    """Generates a valid SessionConfig-compatible dict."""
    return {
        "silence_threshold_s": draw(
            st.floats(min_value=1.0, max_value=60.0,
                       allow_nan=False, allow_infinity=False)
        ),
        "audio_device": draw(st.one_of(st.none(), st.text(min_size=1, max_size=50))),
        "output_path": draw(st.text(min_size=1, max_size=100).filter(lambda s: s.strip())),
        "language_hint": draw(st.one_of(st.none(), st.from_regex(r"[a-z]{2}", fullmatch=True))),
        "session_title": draw(st.text(min_size=1, max_size=100)),
        "audio_renders_base": draw(st.text(min_size=1, max_size=100)),
        "sample_rate": draw(st.integers(min_value=1, max_value=96000)),
        "bit_depth": draw(st.sampled_from([8, 16, 24, 32])),
    }


# ---------------------------------------------------------------------------
# SpeakerProfile strategy
# ---------------------------------------------------------------------------

@st.composite
def speaker_profiles(draw, index=None):
    """Generates a single SpeakerProfile-compatible dict."""
    idx = index if index is not None else draw(st.integers(min_value=1, max_value=20))
    label = f"SPEAKER_{idx - 1:02d}"
    char_id = f"char{idx:02d}"
    embedding = np.random.default_rng(idx).standard_normal(256).astype(np.float32)
    return {
        "speaker_label": label,
        "character_id": char_id,
        "display_name": f"Speaker {idx}",
        "order": idx,
        "centroid_embedding": embedding,
        "segment_count": draw(st.integers(min_value=0, max_value=100)),
        "total_duration_s": draw(
            st.floats(min_value=0.0, max_value=3600.0,
                       allow_nan=False, allow_infinity=False)
        ),
    }


# ---------------------------------------------------------------------------
# DiarizationResult strategy
# ---------------------------------------------------------------------------

@st.composite
def diarization_results(draw, min_speakers=1, max_speakers=5):
    """Generates a DiarizationResult-compatible dict."""
    speaker_count = draw(
        st.integers(min_value=min_speakers, max_value=max_speakers)
    )
    labels = [f"SPEAKER_{i:02d}" for i in range(speaker_count)]

    n_segments = draw(st.integers(min_value=speaker_count, max_value=20))
    segments = []
    current_time = 0.0
    for i in range(n_segments):
        gap = draw(
            st.floats(min_value=0.0, max_value=2.0,
                       allow_nan=False, allow_infinity=False)
        )
        start = round(current_time + gap, 3)
        duration = draw(
            st.floats(min_value=0.1, max_value=5.0,
                       allow_nan=False, allow_infinity=False)
        )
        end = round(start + duration, 3)
        label = draw(st.sampled_from(labels))
        segments.append({
            "speaker_label": label,
            "start_s": start,
            "end_s": end,
        })
        current_time = end

    return {
        "segments": segments,
        "speaker_count": speaker_count,
        "overlap_regions": [],
    }
