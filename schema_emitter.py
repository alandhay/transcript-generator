"""ScriptSchemaV9 JSON document emitter.

Assembles transcription results, speaker profiles, and session metadata
into a valid ScriptSchemaV9 JSON document. Handles structure, sequencing,
overlap cross-referencing, and extraction status.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Union

import TranscriptGenerator
from TranscriptGenerator.config import SessionConfig
from TranscriptGenerator.models import LineSegment, PauseSegment
from TranscriptGenerator.speaker_profile import SpeakerProfile
from TranscriptGenerator.utils import make_item_id

# Confidence threshold below which a segment is considered uncertain.
UNCERTAINTY_THRESHOLD = 0.5


class SchemaEmitter:
    """Produces ScriptSchemaV9-compliant JSON from transcription results.

    Args:
        config: Session configuration providing title, language hint, etc.
    """

    def __init__(self, config: SessionConfig) -> None:
        self._config = config

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def emit(
        self,
        segments: list[Union[LineSegment, PauseSegment]],
        profiles: list[SpeakerProfile],
        session_audio_ref: str,
    ) -> dict:
        """Produce a ScriptSchemaV9-compliant dict.

        Args:
            segments: Ordered list of ``LineSegment`` and ``PauseSegment``
                objects produced by the segment merger.
            profiles: Detected speaker profiles from the diarization engine.
            session_audio_ref: Reference string for the source audio file
                (e.g. an S3 key or local path).

        Returns:
            A dict that validates against ``Schema/ScriptSchemaV9.json``.
        """
        session_id = str(uuid.uuid4())
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # Build a lookup from speaker_label -> character_id
        label_to_char: dict[str, str] = {
            p.speaker_label: p.character_id for p in profiles
        }

        items = self._build_items(segments, label_to_char)
        extraction_status = self._compute_extraction_status(segments)

        schema: dict = {
            "metadata": self._build_metadata(now_iso),
            "sources": self._build_sources(session_audio_ref),
            "characters": self._build_characters(profiles),
            "structure": self._build_structure(),
            "items": items,
            "extractionStatus": extraction_status,
            "provenance": self._build_provenance(
                session_audio_ref, session_id, now_iso
            ),
        }
        return schema

    def write(self, schema: dict, path: str) -> None:
        """Save the schema dict to a JSON file with indent=2.

        Args:
            schema: A ScriptSchemaV9-compliant dict.
            path: Destination file path.
        """
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(schema, fh, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_metadata(self, now_iso: str) -> dict:
        meta: dict = {
            "title": self._config.session_title,
            "scriptNumber": str(uuid.uuid4()),
            "medium": "digital",
            "form": "audio-drama",
            "pipelineVersion": TranscriptGenerator.__version__,
            "batchProcessedAt": now_iso,
        }
        if self._config.language_hint is not None:
            meta["language"] = self._config.language_hint
        return meta

    def _build_sources(self, session_audio_ref: str) -> list[dict]:
        return [
            {
                "id": "source001",
                "label": session_audio_ref,
                "pagination": {"totalPages": 1},
                "inputFormat": "audio-transcript",
                "textLayerUsed": False,
            }
        ]

    def _build_characters(self, profiles: list[SpeakerProfile]) -> list[dict]:
        return [
            {
                "id": p.character_id,
                "name": p.display_name,
                "order": p.order,
                "roleType": "principal",
            }
            for p in profiles
        ]

    def _build_structure(self) -> dict:
        return {
            "acts": [{"id": "act001", "number": 1}],
            "scenes": [{"id": "scene001", "actNumber": 1, "sceneNumber": 1}],
        }

    def _build_items(
        self,
        segments: list[Union[LineSegment, PauseSegment]],
        label_to_char: dict[str, str],
    ) -> list[dict]:
        """Build the items array with proper sequencing and overlap handling."""
        raw_items: list[dict] = []
        global_num = 0

        for seg in segments:
            global_num += 1
            item_id = make_item_id(global_num)

            if isinstance(seg, LineSegment):
                item = self._make_line_item(
                    seg, item_id, global_num, label_to_char
                )
            elif isinstance(seg, PauseSegment):
                item = self._make_pause_item(seg, item_id, global_num)
            else:
                continue  # pragma: no cover

            raw_items.append(item)

        # Post-process overlaps: pair up overlapping lines
        self._apply_overlap_cross_refs(raw_items, segments)

        return raw_items

    def _make_line_item(
        self,
        seg: LineSegment,
        item_id: str,
        global_num: int,
        label_to_char: dict[str, str],
    ) -> dict:
        char_id = label_to_char.get(seg.speaker_label, "char00")
        item: dict = {
            "id": item_id,
            "globalItemNumber": global_num,
            "type": "line",
            "seq": {
                "actNumber": 1,
                "sceneNumber": 1,
                "itemNumberInScene": global_num,
            },
            "characterId": char_id,
            "text": seg.text,
            "deliveryMode": "spoken",
        }
        # Mark low-confidence segments for review
        if seg.confidence < UNCERTAINTY_THRESHOLD:
            item["ingestion"] = {"needsReview": True}
        return item

    def _make_pause_item(
        self,
        seg: PauseSegment,
        item_id: str,
        global_num: int,
    ) -> dict:
        item: dict = {
            "id": item_id,
            "globalItemNumber": global_num,
            "type": "pause",
            "seq": {
                "actNumber": 1,
                "sceneNumber": 1,
                "itemNumberInScene": global_num,
            },
            "pauseSubtype": seg.pause_subtype,
            "durationSeconds": seg.duration_s,
        }
        return item

    def _apply_overlap_cross_refs(
        self,
        items: list[dict],
        segments: list[Union[LineSegment, PauseSegment]],
    ) -> None:
        """Set overlapType and overlapTargetId on overlapping line pairs.

        For each pair of consecutive overlapping LineSegments, the first
        gets ``overlapType="overlaps"`` and the second gets
        ``overlapType="overlapped-by"``.  Each references the other via
        ``overlapTargetId``.
        """
        # Build index: position -> (item, segment)
        line_entries: list[tuple[int, dict, LineSegment]] = []
        for idx, (item, seg) in enumerate(zip(items, segments)):
            if isinstance(seg, LineSegment) and seg.is_overlapping:
                line_entries.append((idx, item, seg))

        # Pair overlapping lines: match by overlap_with labels
        paired: set[int] = set()
        for i, (idx_a, item_a, seg_a) in enumerate(line_entries):
            if idx_a in paired:
                continue
            for j in range(i + 1, len(line_entries)):
                idx_b, item_b, seg_b = line_entries[j]
                if idx_b in paired:
                    continue
                # They overlap if each references the other's speaker
                if (
                    seg_a.overlap_with == seg_b.speaker_label
                    and seg_b.overlap_with == seg_a.speaker_label
                ):
                    item_a["overlapType"] = "overlaps"
                    item_a["overlapTargetId"] = item_b["id"]
                    item_b["overlapType"] = "overlapped-by"
                    item_b["overlapTargetId"] = item_a["id"]
                    paired.add(idx_a)
                    paired.add(idx_b)
                    break

    def _compute_extraction_status(
        self,
        segments: list[Union[LineSegment, PauseSegment]],
    ) -> str:
        """Return 'complete' if all line segments are confident, else 'partial'."""
        for seg in segments:
            if isinstance(seg, LineSegment) and seg.confidence < UNCERTAINTY_THRESHOLD:
                return "partial"
        return "complete"

    def _build_provenance(
        self,
        session_audio_ref: str,
        session_id: str,
        now_iso: str,
    ) -> dict:
        return {
            "sourceFiles": [session_audio_ref],
            "schemaVersion": "v9",
            "sessionId": session_id,
            "generatedAt": now_iso,
        }
