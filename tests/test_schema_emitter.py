"""Tests for TranscriptGenerator.schema_emitter — ScriptSchemaV9 output generation."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from TranscriptGenerator.config import SessionConfig
from TranscriptGenerator.models import LineSegment, PauseSegment, WordTimestamp
from TranscriptGenerator.schema_emitter import SchemaEmitter, UNCERTAINTY_THRESHOLD
from TranscriptGenerator.speaker_profile import SpeakerProfile


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_schema_path() -> Path:
    """Locate ScriptSchemaV9.json by searching upward from the test file.

    Searches parent directories for Schema/ScriptSchemaV9.json, checking
    both direct children and grandchildren (for multi-root workspace layouts
    like ScriptBuddy/scriptbuddy-tts/Schema/).
    """
    # Direct sibling of the TranscriptGenerator package
    candidate = Path(__file__).resolve().parents[2] / "Schema" / "ScriptSchemaV9.json"
    if candidate.exists():
        return candidate

    # Walk up parent directories and check immediate children + grandchildren
    current = Path(__file__).resolve().parent
    for _ in range(8):
        current = current.parent
        candidate = current / "Schema" / "ScriptSchemaV9.json"
        if candidate.exists():
            return candidate
        # Check subdirectories up to 3 levels deep (non-recursive, explicit)
        try:
            for child in current.iterdir():
                if not child.is_dir() or child.name.startswith("."):
                    continue
                candidate = child / "Schema" / "ScriptSchemaV9.json"
                if candidate.exists():
                    return candidate
                for grandchild in child.iterdir():
                    if not grandchild.is_dir() or grandchild.name.startswith("."):
                        continue
                    candidate = grandchild / "Schema" / "ScriptSchemaV9.json"
                    if candidate.exists():
                        return candidate
                    for great_grandchild in grandchild.iterdir():
                        if not great_grandchild.is_dir() or great_grandchild.name.startswith("."):
                            continue
                        candidate = great_grandchild / "Schema" / "ScriptSchemaV9.json"
                        if candidate.exists():
                            return candidate
        except PermissionError:
            continue
    raise FileNotFoundError("Cannot locate Schema/ScriptSchemaV9.json")


SCHEMA_PATH = _find_schema_path()


def _load_schema() -> dict:
    with open(SCHEMA_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def _validate_against_schema(doc: dict) -> None:
    """Validate *doc* against ScriptSchemaV9.json using jsonschema."""
    import jsonschema

    schema = _load_schema()
    jsonschema.validate(instance=doc, schema=schema)


def _make_config(**overrides) -> SessionConfig:
    defaults = {
        "session_title": "Test Session",
        "language_hint": "en",
        "output_path": "out.json",
    }
    defaults.update(overrides)
    return SessionConfig(**defaults)


def _make_profile(index: int = 1) -> SpeakerProfile:
    return SpeakerProfile(
        speaker_label=f"SPEAKER_{index - 1:02d}",
        character_id=f"char{index:02d}",
        display_name=f"Speaker {index}",
        order=index,
        centroid_embedding=np.zeros(256, dtype=np.float32),
    )


def _make_line(
    speaker_label: str = "SPEAKER_00",
    text: str = "Hello world",
    start: float = 0.0,
    end: float = 1.0,
    confidence: float = 0.9,
    overlap_with: str | None = None,
    is_overlapping: bool = False,
) -> LineSegment:
    return LineSegment(
        speaker_label=speaker_label,
        text=text,
        start_s=start,
        end_s=end,
        confidence=confidence,
        overlap_with=overlap_with,
        is_overlapping=is_overlapping,
    )


def _make_pause(
    start: float = 1.0,
    end: float = 2.5,
    duration: float = 1.5,
) -> PauseSegment:
    return PauseSegment(start_s=start, end_s=end, duration_s=duration)


# ---------------------------------------------------------------------------
# Tests: metadata
# ---------------------------------------------------------------------------


class TestMetadata:
    def test_required_metadata_fields(self):
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([], [_make_profile()], "audio.wav")
        meta = result["metadata"]
        assert meta["title"] == "Test Session"
        assert meta["medium"] == "digital"
        assert meta["form"] == "audio-drama"
        assert "scriptNumber" in meta
        assert "pipelineVersion" in meta
        assert "batchProcessedAt" in meta

    def test_language_hint_included(self):
        cfg = _make_config(language_hint="fr")
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([], [_make_profile()], "audio.wav")
        assert result["metadata"]["language"] == "fr"

    def test_language_hint_omitted_when_none(self):
        cfg = _make_config(language_hint=None)
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([], [_make_profile()], "audio.wav")
        assert "language" not in result["metadata"]

    def test_pipeline_version_matches_package(self):
        import TranscriptGenerator

        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([], [_make_profile()], "audio.wav")
        assert result["metadata"]["pipelineVersion"] == TranscriptGenerator.__version__

    def test_batch_processed_at_is_iso8601(self):
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([], [_make_profile()], "audio.wav")
        ts = result["metadata"]["batchProcessedAt"]
        # Should end with Z and contain T separator
        assert "T" in ts
        assert ts.endswith("Z")


# ---------------------------------------------------------------------------
# Tests: sources
# ---------------------------------------------------------------------------


class TestSources:
    def test_single_source_entry(self):
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([], [_make_profile()], "session_audio.wav")
        sources = result["sources"]
        assert len(sources) == 1
        src = sources[0]
        assert src["id"] == "source001"
        assert src["label"] == "session_audio.wav"
        assert src["pagination"] == {"totalPages": 1}
        assert src["inputFormat"] == "audio-transcript"
        assert src["textLayerUsed"] is False


# ---------------------------------------------------------------------------
# Tests: characters
# ---------------------------------------------------------------------------


class TestCharacters:
    def test_characters_from_profiles(self):
        profiles = [_make_profile(1), _make_profile(2)]
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([], profiles, "audio.wav")
        chars = result["characters"]
        assert len(chars) == 2
        assert chars[0] == {
            "id": "char01",
            "name": "Speaker 1",
            "order": 1,
            "roleType": "principal",
        }
        assert chars[1] == {
            "id": "char02",
            "name": "Speaker 2",
            "order": 2,
            "roleType": "principal",
        }


# ---------------------------------------------------------------------------
# Tests: structure
# ---------------------------------------------------------------------------


class TestStructure:
    def test_single_act_and_scene(self):
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([], [_make_profile()], "audio.wav")
        structure = result["structure"]
        assert structure["acts"] == [{"id": "act001", "number": 1}]
        assert structure["scenes"] == [
            {"id": "scene001", "actNumber": 1, "sceneNumber": 1}
        ]


# ---------------------------------------------------------------------------
# Tests: items
# ---------------------------------------------------------------------------


class TestItems:
    def test_line_item_fields(self):
        profile = _make_profile(1)
        line = _make_line(speaker_label="SPEAKER_00", text="To be or not to be")
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([line], [profile], "audio.wav")
        items = result["items"]
        assert len(items) == 1
        item = items[0]
        assert item["id"] == "item001"
        assert item["globalItemNumber"] == 1
        assert item["type"] == "line"
        assert item["characterId"] == "char01"
        assert item["text"] == "To be or not to be"
        assert item["deliveryMode"] == "spoken"
        assert item["seq"] == {
            "actNumber": 1,
            "sceneNumber": 1,
            "itemNumberInScene": 1,
        }

    def test_pause_item_fields(self):
        pause = _make_pause(duration=2.0)
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([pause], [_make_profile()], "audio.wav")
        items = result["items"]
        assert len(items) == 1
        item = items[0]
        assert item["type"] == "pause"
        assert item["pauseSubtype"] == "pause"
        assert item["durationSeconds"] == 2.0

    def test_long_pause_subtype(self):
        pause = _make_pause(duration=5.0)
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([pause], [_make_profile()], "audio.wav")
        assert result["items"][0]["pauseSubtype"] == "long-pause"

    def test_sequential_numbering(self):
        profile = _make_profile(1)
        segments = [
            _make_line(text="Line one"),
            _make_pause(),
            _make_line(text="Line two"),
        ]
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit(segments, [profile], "audio.wav")
        items = result["items"]
        assert [i["globalItemNumber"] for i in items] == [1, 2, 3]
        assert [i["seq"]["itemNumberInScene"] for i in items] == [1, 2, 3]

    def test_low_confidence_marked_needs_review(self):
        line = _make_line(confidence=0.3)
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([line], [_make_profile()], "audio.wav")
        item = result["items"][0]
        assert item["ingestion"]["needsReview"] is True

    def test_high_confidence_no_ingestion(self):
        line = _make_line(confidence=0.8)
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([line], [_make_profile()], "audio.wav")
        item = result["items"][0]
        assert "ingestion" not in item


# ---------------------------------------------------------------------------
# Tests: overlap handling
# ---------------------------------------------------------------------------


class TestOverlaps:
    def test_overlap_cross_references(self):
        profile_a = _make_profile(1)
        profile_b = _make_profile(2)
        line_a = _make_line(
            speaker_label="SPEAKER_00",
            text="I think",
            overlap_with="SPEAKER_01",
            is_overlapping=True,
        )
        line_b = _make_line(
            speaker_label="SPEAKER_01",
            text="No wait",
            overlap_with="SPEAKER_00",
            is_overlapping=True,
        )
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([line_a, line_b], [profile_a, profile_b], "audio.wav")
        items = result["items"]
        assert items[0]["overlapType"] == "overlaps"
        assert items[0]["overlapTargetId"] == items[1]["id"]
        assert items[1]["overlapType"] == "overlapped-by"
        assert items[1]["overlapTargetId"] == items[0]["id"]

    def test_non_overlapping_lines_have_no_overlap_fields(self):
        line = _make_line()
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([line], [_make_profile()], "audio.wav")
        item = result["items"][0]
        assert "overlapType" not in item
        assert "overlapTargetId" not in item


# ---------------------------------------------------------------------------
# Tests: extraction status
# ---------------------------------------------------------------------------


class TestExtractionStatus:
    def test_complete_when_all_confident(self):
        segments = [_make_line(confidence=0.9), _make_line(confidence=0.7)]
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit(segments, [_make_profile()], "audio.wav")
        assert result["extractionStatus"] == "complete"

    def test_partial_when_low_confidence(self):
        segments = [_make_line(confidence=0.9), _make_line(confidence=0.3)]
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit(segments, [_make_profile()], "audio.wav")
        assert result["extractionStatus"] == "partial"

    def test_complete_with_only_pauses(self):
        segments = [_make_pause()]
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit(segments, [_make_profile()], "audio.wav")
        assert result["extractionStatus"] == "complete"

    def test_complete_with_empty_segments(self):
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([], [_make_profile()], "audio.wav")
        assert result["extractionStatus"] == "complete"

    def test_boundary_confidence_exactly_threshold(self):
        # Confidence exactly at threshold should be "complete"
        segments = [_make_line(confidence=UNCERTAINTY_THRESHOLD)]
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit(segments, [_make_profile()], "audio.wav")
        assert result["extractionStatus"] == "complete"


# ---------------------------------------------------------------------------
# Tests: provenance
# ---------------------------------------------------------------------------


class TestProvenance:
    def test_provenance_fields(self):
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([], [_make_profile()], "s3://bucket/audio.wav")
        prov = result["provenance"]
        assert prov["sourceFiles"] == ["s3://bucket/audio.wav"]
        assert prov["schemaVersion"] == "v9"
        assert "sessionId" in prov
        assert "generatedAt" in prov
        # generatedAt should be ISO 8601
        assert "T" in prov["generatedAt"]
        assert prov["generatedAt"].endswith("Z")


# ---------------------------------------------------------------------------
# Tests: write method
# ---------------------------------------------------------------------------


class TestWrite:
    def test_write_creates_json_file(self):
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([], [_make_profile()], "audio.wav")
        with tempfile.NamedTemporaryFile(
            suffix=".json", delete=False, mode="w"
        ) as tmp:
            tmp_path = tmp.name
        try:
            emitter.write(result, tmp_path)
            with open(tmp_path, encoding="utf-8") as fh:
                loaded = json.load(fh)
            assert loaded["metadata"]["title"] == "Test Session"
        finally:
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Tests: full schema validation
# ---------------------------------------------------------------------------


class TestSchemaValidation:
    def test_empty_segments_validates(self):
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([], [_make_profile()], "audio.wav")
        _validate_against_schema(result)

    def test_single_line_validates(self):
        profile = _make_profile(1)
        line = _make_line(speaker_label="SPEAKER_00", text="Hello")
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([line], [profile], "audio.wav")
        _validate_against_schema(result)

    def test_line_and_pause_validates(self):
        profile = _make_profile(1)
        segments = [
            _make_line(speaker_label="SPEAKER_00", text="Hello"),
            _make_pause(duration=2.0),
            _make_line(speaker_label="SPEAKER_00", text="World"),
        ]
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit(segments, [profile], "audio.wav")
        _validate_against_schema(result)

    def test_overlapping_lines_validate(self):
        profiles = [_make_profile(1), _make_profile(2)]
        segments = [
            _make_line(
                speaker_label="SPEAKER_00",
                text="I think",
                overlap_with="SPEAKER_01",
                is_overlapping=True,
            ),
            _make_line(
                speaker_label="SPEAKER_01",
                text="No wait",
                overlap_with="SPEAKER_00",
                is_overlapping=True,
            ),
        ]
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit(segments, profiles, "audio.wav")
        _validate_against_schema(result)

    def test_low_confidence_line_validates(self):
        profile = _make_profile(1)
        line = _make_line(confidence=0.2)
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit([line], [profile], "audio.wav")
        _validate_against_schema(result)

    def test_multiple_speakers_validates(self):
        profiles = [_make_profile(i) for i in range(1, 5)]
        segments = [
            _make_line(speaker_label=f"SPEAKER_{i:02d}", text=f"Line {i}")
            for i in range(4)
        ]
        cfg = _make_config(language_hint=None)
        emitter = SchemaEmitter(cfg)
        result = emitter.emit(segments, profiles, "audio.wav")
        _validate_against_schema(result)

    def test_long_pause_validates(self):
        profile = _make_profile(1)
        segments = [_make_pause(duration=5.0)]
        cfg = _make_config()
        emitter = SchemaEmitter(cfg)
        result = emitter.emit(segments, [profile], "audio.wav")
        _validate_against_schema(result)
