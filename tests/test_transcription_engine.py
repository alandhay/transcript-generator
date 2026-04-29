"""Unit tests for TranscriptionEngine.

All tests mock faster-whisper so the actual model is never loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Lightweight stubs that mimic faster-whisper's return types
# ---------------------------------------------------------------------------

@dataclass
class _FakeWord:
    word: str
    start: float
    end: float
    probability: float


@dataclass
class _FakeSegment:
    words: list[_FakeWord] | None


@dataclass
class _FakeTranscriptionInfo:
    language: str = "en"
    language_probability: float = 0.98


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_audio(duration_s: float = 1.0, sample_rate: int = 16000) -> np.ndarray:
    """Return a silent float32 audio array of the given duration."""
    return np.zeros(int(duration_s * sample_rate), dtype=np.float32)


def _build_fake_segments(word_data: list[tuple[str, float, float, float]]) -> list[_FakeSegment]:
    """Build a list of _FakeSegment from (word, start, end, prob) tuples."""
    words = [_FakeWord(w, s, e, p) for w, s, e, p in word_data]
    return [_FakeSegment(words=words)]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestTranscriptionEngineInit:
    """Tests for __init__ behaviour."""

    def test_raises_when_faster_whisper_not_installed(self):
        """TranscriptionError is raised when faster-whisper is missing."""
        with patch("TranscriptGenerator.transcription_engine._WhisperModel", None):
            from TranscriptGenerator.transcription_engine import TranscriptionEngine, TranscriptionError
            with pytest.raises(TranscriptionError, match="faster-whisper is not installed"):
                TranscriptionEngine()

    def test_raises_on_model_load_failure(self):
        """TranscriptionError wraps model-loading exceptions."""
        mock_cls = MagicMock(side_effect=RuntimeError("bad model"))
        with patch("TranscriptGenerator.transcription_engine._WhisperModel", mock_cls):
            from TranscriptGenerator.transcription_engine import TranscriptionEngine, TranscriptionError
            with pytest.raises(TranscriptionError, match="Failed to load Whisper model"):
                TranscriptionEngine(model_size="tiny")

    def test_successful_init(self):
        """Engine initialises when the model loads without error."""
        mock_cls = MagicMock()
        with patch("TranscriptGenerator.transcription_engine._WhisperModel", mock_cls):
            from TranscriptGenerator.transcription_engine import TranscriptionEngine
            engine = TranscriptionEngine(model_size="base", language="en")
            assert engine.model_size == "base"
            assert engine.language == "en"
            mock_cls.assert_called_once_with("base", device="cpu", compute_type="float32")


class TestTranscribe:
    """Tests for the transcribe() method."""

    def _make_engine(self, mock_model: MagicMock) -> "TranscriptionEngine":
        mock_cls = MagicMock(return_value=mock_model)
        with patch("TranscriptGenerator.transcription_engine._WhisperModel", mock_cls):
            from TranscriptGenerator.transcription_engine import TranscriptionEngine
            return TranscriptionEngine(model_size="base")

    def test_empty_audio_returns_empty_list(self):
        """An empty audio array produces no words."""
        mock_model = MagicMock()
        engine = self._make_engine(mock_model)
        result = engine.transcribe(np.array([], dtype=np.float32))
        assert result == []
        mock_model.transcribe.assert_not_called()

    def test_basic_transcription(self):
        """Words are extracted with correct fields from model output."""
        word_data = [
            (" Hello", 0.0, 0.5, 0.95),
            (" world", 0.5, 1.0, 0.88),
        ]
        fake_segments = _build_fake_segments(word_data)
        info = _FakeTranscriptionInfo()

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (iter(fake_segments), info)
        engine = self._make_engine(mock_model)

        result = engine.transcribe(_make_audio(1.0))

        assert len(result) == 2
        assert result[0].word == " Hello"
        assert result[0].start_s == 0.0
        assert result[0].end_s == 0.5
        assert result[0].confidence == 0.95
        assert result[1].word == " world"

    def test_preserves_filler_words(self):
        """Filler words and false starts are preserved verbatim."""
        word_data = [
            (" um", 0.0, 0.3, 0.70),
            (" like", 0.3, 0.6, 0.80),
            (" uh", 0.6, 0.8, 0.65),
            (" yeah", 0.8, 1.2, 0.90),
        ]
        fake_segments = _build_fake_segments(word_data)
        info = _FakeTranscriptionInfo()

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (iter(fake_segments), info)
        engine = self._make_engine(mock_model)

        result = engine.transcribe(_make_audio(1.5))
        words = [w.word.strip() for w in result]
        assert "um" in words
        assert "uh" in words
        assert "like" in words

    def test_multiple_segments(self):
        """Words from multiple segments are concatenated in order."""
        seg1 = _FakeSegment(words=[_FakeWord(" Hi", 0.0, 0.3, 0.9)])
        seg2 = _FakeSegment(words=[_FakeWord(" there", 0.5, 0.9, 0.85)])
        info = _FakeTranscriptionInfo()

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (iter([seg1, seg2]), info)
        engine = self._make_engine(mock_model)

        result = engine.transcribe(_make_audio(1.0))
        assert len(result) == 2
        assert result[0].word == " Hi"
        assert result[1].word == " there"

    def test_segment_with_no_words_is_skipped(self):
        """Segments where words is None are silently skipped."""
        seg_no_words = _FakeSegment(words=None)
        seg_with_words = _FakeSegment(words=[_FakeWord(" ok", 0.0, 0.3, 0.9)])
        info = _FakeTranscriptionInfo()

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (iter([seg_no_words, seg_with_words]), info)
        engine = self._make_engine(mock_model)

        result = engine.transcribe(_make_audio(0.5))
        assert len(result) == 1
        assert result[0].word == " ok"

    def test_confidence_scores_are_preserved(self):
        """Each word carries its per-word confidence score."""
        word_data = [
            (" clear", 0.0, 0.5, 0.99),
            (" mumble", 0.5, 1.0, 0.42),
        ]
        fake_segments = _build_fake_segments(word_data)
        info = _FakeTranscriptionInfo()

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (iter(fake_segments), info)
        engine = self._make_engine(mock_model)

        result = engine.transcribe(_make_audio(1.0))
        assert result[0].confidence == 0.99
        assert result[1].confidence == 0.42

    def test_language_passed_to_model(self):
        """When language is set, it is forwarded to the model."""
        mock_model = MagicMock()
        mock_model.transcribe.return_value = (iter([]), _FakeTranscriptionInfo())

        mock_cls = MagicMock(return_value=mock_model)
        with patch("TranscriptGenerator.transcription_engine._WhisperModel", mock_cls):
            from TranscriptGenerator.transcription_engine import TranscriptionEngine
            engine = TranscriptionEngine(model_size="base", language="fr")

        engine.transcribe(_make_audio(0.5))
        call_kwargs = mock_model.transcribe.call_args[1]
        assert call_kwargs["language"] == "fr"

    def test_language_omitted_when_none(self):
        """When language is None, the 'language' kwarg is not passed."""
        mock_model = MagicMock()
        mock_model.transcribe.return_value = (iter([]), _FakeTranscriptionInfo())

        mock_cls = MagicMock(return_value=mock_model)
        with patch("TranscriptGenerator.transcription_engine._WhisperModel", mock_cls):
            from TranscriptGenerator.transcription_engine import TranscriptionEngine
            engine = TranscriptionEngine(model_size="base", language=None)

        engine.transcribe(_make_audio(0.5))
        call_kwargs = mock_model.transcribe.call_args[1]
        assert "language" not in call_kwargs

    def test_transcription_failure_raises_error(self):
        """A model exception is wrapped in TranscriptionError."""
        mock_model = MagicMock()
        mock_model.transcribe.side_effect = RuntimeError("decode error")

        engine = self._make_engine(mock_model)
        from TranscriptGenerator.transcription_engine import TranscriptionError
        with pytest.raises(TranscriptionError, match="Transcription failed"):
            engine.transcribe(_make_audio(1.0))


class TestTranscribeStreaming:
    """Tests for the transcribe_streaming() method."""

    def _make_engine(self, mock_model: MagicMock) -> "TranscriptionEngine":
        mock_cls = MagicMock(return_value=mock_model)
        with patch("TranscriptGenerator.transcription_engine._WhisperModel", mock_cls):
            from TranscriptGenerator.transcription_engine import TranscriptionEngine
            return TranscriptionEngine(model_size="base")

    def test_streaming_returns_words(self):
        """transcribe_streaming produces WordTimestamp objects."""
        word_data = [(" test", 0.0, 0.4, 0.91)]
        fake_segments = _build_fake_segments(word_data)
        info = _FakeTranscriptionInfo()

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (iter(fake_segments), info)
        engine = self._make_engine(mock_model)

        result = engine.transcribe_streaming(_make_audio(0.5))
        assert len(result) == 1
        assert result[0].word == " test"
        assert result[0].confidence == 0.91

    def test_streaming_empty_chunk(self):
        """An empty chunk returns an empty list without calling the model."""
        mock_model = MagicMock()
        engine = self._make_engine(mock_model)

        result = engine.transcribe_streaming(np.array([], dtype=np.float32))
        assert result == []
        mock_model.transcribe.assert_not_called()

    def test_beam_size_and_word_timestamps_enabled(self):
        """Both transcribe and transcribe_streaming use beam_size=5 and word_timestamps=True."""
        mock_model = MagicMock()
        mock_model.transcribe.return_value = (iter([]), _FakeTranscriptionInfo())
        engine = self._make_engine(mock_model)

        engine.transcribe_streaming(_make_audio(0.5))
        call_kwargs = mock_model.transcribe.call_args[1]
        assert call_kwargs["beam_size"] == 5
        assert call_kwargs["word_timestamps"] is True
