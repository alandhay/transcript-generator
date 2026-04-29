"""Speaker diarization engine powered by pyannote.audio 3.1.

Identifies and distinguishes speakers using the speaker-diarization-3.1
pipeline, producing speaker-labelled segments with overlap detection.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from TranscriptGenerator.models import (
    DiarizationResult,
    DiarizedSegment,
    OverlapRegion,
)
from TranscriptGenerator.speaker_profile import SpeakerProfile
from TranscriptGenerator.utils import make_character_id


class DiarizationError(Exception):
    """Raised when the diarization pipeline is unavailable or fails."""


class DiarizationEngine:
    """Runs pyannote.audio speaker-diarization-3.1 on complete session audio.

    Parameters
    ----------
    auth_token:
        Optional Hugging Face auth token required to download the
        pyannote pipeline weights.  If *None*, the pipeline will
        attempt to load from cache or public access.
    """

    def __init__(self, auth_token: str | None = None) -> None:
        self._pipeline = None
        self._last_result: DiarizationResult | None = None
        # Ordered mapping of pyannote label -> detection order (1-based)
        self._speaker_order: OrderedDict[str, int] = OrderedDict()

        try:
            from pyannote.audio import Pipeline  # type: ignore[import-untyped]

            self._pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=auth_token,
            )
        except (ImportError, Exception):
            # pyannote.audio not installed or model download failed —
            # pipeline stays None; diarize() will raise DiarizationError.
            self._pipeline = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def diarize(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
    ) -> DiarizationResult:
        """Run full diarization on the complete session audio.

        Parameters
        ----------
        audio:
            Mono audio as a 1-D float32 numpy array.
        sample_rate:
            Sample rate of *audio* (default 16 000 Hz).

        Returns
        -------
        DiarizationResult
            Segments attributed to speakers, speaker count, and
            overlap regions.

        Raises
        ------
        DiarizationError
            If the pyannote pipeline could not be loaded.
        """
        if self._pipeline is None:
            raise DiarizationError(
                "pyannote.audio pipeline is not available. "
                "Ensure pyannote.audio is installed and the model "
                "weights are accessible."
            )

        pipeline_input = self._prepare_input(audio, sample_rate)
        annotation = self._pipeline(pipeline_input)

        # ----- Extract segments -----
        segments: list[DiarizedSegment] = []
        self._speaker_order = OrderedDict()
        order_counter = 0

        for segment, _, label in annotation.itertracks(yield_label=True):
            if label not in self._speaker_order:
                order_counter += 1
                self._speaker_order[label] = order_counter

            segments.append(
                DiarizedSegment(
                    speaker_label=label,
                    start_s=segment.start,
                    end_s=segment.end,
                )
            )

        # ----- Detect overlap regions -----
        overlap_regions = self._extract_overlaps(annotation)

        speaker_count = len(self._speaker_order)

        self._last_result = DiarizationResult(
            segments=segments,
            speaker_count=speaker_count,
            overlap_regions=overlap_regions,
        )
        return self._last_result

    def get_speaker_profiles(self) -> list[SpeakerProfile]:
        """Return detected speaker profiles after diarization.

        Each profile has:
        - ``character_id`` from :func:`make_character_id` (1-based order)
        - ``display_name`` of the form ``"Speaker N"``
        - ``order`` matching the detection sequence
        - ``centroid_embedding`` initialised to a 256-dim zero vector
        - ``speaker_label`` set to the pyannote label

        Returns
        -------
        list[SpeakerProfile]
            One profile per unique speaker, ordered by detection sequence.
        """
        profiles: list[SpeakerProfile] = []
        for label, order in self._speaker_order.items():
            profiles.append(
                SpeakerProfile(
                    speaker_label=label,
                    character_id=make_character_id(order),
                    display_name=f"Speaker {order}",
                    order=order,
                    centroid_embedding=np.zeros(256),
                    segment_count=0,
                    total_duration_s=0.0,
                )
            )
        return profiles

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _prepare_input(audio: np.ndarray, sample_rate: int) -> dict:
        """Convert a numpy audio array to pyannote-compatible input.

        Returns a dict with ``"waveform"`` (torch tensor of shape
        ``(1, 1, T)``) and ``"sample_rate"``.  If torch is not
        installed, falls back to a plain dict with the numpy array
        so that mock pipelines still work in tests.
        """
        try:
            import torch  # type: ignore[import-untyped]

            waveform = torch.tensor(audio, dtype=torch.float32)
            if waveform.ndim == 1:
                waveform = waveform.unsqueeze(0).unsqueeze(0)  # (1, 1, T)
            elif waveform.ndim == 2:
                waveform = waveform.unsqueeze(0)  # (1, C, T)

            return {"waveform": waveform, "sample_rate": sample_rate}
        except ImportError:
            # torch not available — return raw numpy for mock pipelines
            return {"waveform": audio, "sample_rate": sample_rate}

    @staticmethod
    def _extract_overlaps(annotation) -> list[OverlapRegion]:  # noqa: ANN001
        """Identify time regions where multiple speakers are active.

        Uses the annotation's ``get_overlap()`` method to find regions
        with simultaneous speakers, then determines which speakers
        participate in each overlap.
        """
        overlap_regions: list[OverlapRegion] = []

        try:
            overlap_timeline = annotation.get_overlap()
        except AttributeError:
            return overlap_regions

        for overlap_segment in overlap_timeline:
            # Find which speakers are active during this overlap
            active_speakers: list[str] = []
            for segment, _, label in annotation.itertracks(yield_label=True):
                # Check if the diarized segment overlaps with the overlap region
                if segment.start < overlap_segment.end and segment.end > overlap_segment.start:
                    if label not in active_speakers:
                        active_speakers.append(label)

            if len(active_speakers) >= 2:
                overlap_regions.append(
                    OverlapRegion(
                        speakers=active_speakers,
                        start_s=overlap_segment.start,
                        end_s=overlap_segment.end,
                    )
                )

        return overlap_regions
