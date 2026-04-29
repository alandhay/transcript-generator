"""Speech-to-text transcription engine powered by faster-whisper.

Converts audio chunks into verbatim text with word-level timestamps
and confidence scores using the CTranslate2-accelerated Whisper model.
"""

from __future__ import annotations

import numpy as np

from TranscriptGenerator.models import WordTimestamp


class TranscriptionError(Exception):
    """Raised when transcription fails."""


try:
    from faster_whisper import WhisperModel as _WhisperModel
except ImportError:  # pragma: no cover
    _WhisperModel = None  # type: ignore[assignment,misc]


class TranscriptionEngine:
    """Wraps faster-whisper to produce word-level timestamps.

    Parameters
    ----------
    model_size:
        Whisper model variant, e.g. ``"large-v3"``, ``"base"``.
    language:
        Optional BCP-47 language code (e.g. ``"en"``).  When *None*,
        Whisper auto-detects the language.
    """

    def __init__(self, model_size: str = "large-v3", language: str | None = None) -> None:
        if _WhisperModel is None:
            raise TranscriptionError(
                "faster-whisper is not installed. "
                "Install it with: pip install faster-whisper"
            )
        self.model_size = model_size
        self.language = language
        try:
            self._model = _WhisperModel(
                model_size,
                device="cpu",
                compute_type="float32",
            )
        except Exception as exc:
            raise TranscriptionError(
                f"Failed to load Whisper model '{model_size}': {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def transcribe(self, audio: np.ndarray) -> list[WordTimestamp]:
        """Transcribe a complete audio array and return word-level timestamps.

        Parameters
        ----------
        audio:
            1-D float32 numpy array of audio samples at 16 kHz.

        Returns
        -------
        list[WordTimestamp]
            Chronologically ordered words with start/end times and
            confidence scores.
        """
        return self._run_transcription(audio)

    def transcribe_streaming(self, audio_chunk: np.ndarray) -> list[WordTimestamp]:
        """Transcribe a single audio chunk for near-real-time feedback.

        Behaves like :meth:`transcribe` but is intended for smaller
        chunks so the caller can display partial results while
        recording continues.

        Parameters
        ----------
        audio_chunk:
            1-D float32 numpy array of audio samples at 16 kHz.

        Returns
        -------
        list[WordTimestamp]
            Words detected in this chunk.
        """
        return self._run_transcription(audio_chunk)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_transcription(self, audio: np.ndarray) -> list[WordTimestamp]:
        """Core transcription logic shared by both public methods."""
        if audio.size == 0:
            return []

        transcribe_kwargs: dict = {
            "word_timestamps": True,
            "beam_size": 5,
            # Preserve verbatim output: disable any post-processing that
            # would strip filler words, false starts, or repeated words.
            "suppress_blank": False,
        }
        if self.language is not None:
            transcribe_kwargs["language"] = self.language

        try:
            segments, _info = self._model.transcribe(audio, **transcribe_kwargs)
        except Exception as exc:
            raise TranscriptionError(f"Transcription failed: {exc}") from exc

        words: list[WordTimestamp] = []
        for segment in segments:
            if segment.words is None:
                continue
            for w in segment.words:
                words.append(
                    WordTimestamp(
                        word=w.word,
                        start_s=w.start,
                        end_s=w.end,
                        confidence=w.probability,
                    )
                )
        return words
