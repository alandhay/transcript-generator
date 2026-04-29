"""Tests for TranscriptGenerator.audio_slicer — per-line MP3 slicing and manifest generation."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import pytest

from TranscriptGenerator.audio_slicer import AudioSlicer, AudioSliceError, SliceResult
from TranscriptGenerator.config import SessionConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(**overrides) -> SessionConfig:
    """Create a SessionConfig with a temporary audio_renders_base."""
    defaults = {
        "session_title": "Test Session",
        "audio_renders_base": "",  # will be overridden per test
    }
    defaults.update(overrides)
    return SessionConfig(**defaults)


def _make_schema(
    lines: list[dict] | None = None,
    characters: list[dict] | None = None,
    pauses: list[dict] | None = None,
) -> dict:
    """Build a minimal ScriptSchemaV9-like dict with items and characters."""
    if characters is None:
        characters = [
            {"id": "char01", "name": "Speaker 1", "order": 1, "roleType": "principal"},
        ]
    items = []
    if lines is not None:
        items.extend(lines)
    if pauses is not None:
        items.extend(pauses)
    return {"items": items, "characters": characters}


def _make_line_item(
    item_id: str = "item001",
    character_id: str = "char01",
    text: str = "Hello world",
) -> dict:
    return {
        "id": item_id,
        "globalItemNumber": 1,
        "type": "line",
        "characterId": character_id,
        "text": text,
        "deliveryMode": "spoken",
        "seq": {"actNumber": 1, "sceneNumber": 1, "itemNumberInScene": 1},
    }


def _make_pause_item(item_id: str = "item002") -> dict:
    return {
        "id": item_id,
        "globalItemNumber": 2,
        "type": "pause",
        "pauseSubtype": "pause",
        "durationSeconds": 2.0,
        "seq": {"actNumber": 1, "sceneNumber": 1, "itemNumberInScene": 2},
    }


class FakeAudioSegment:
    """Minimal stand-in for pydub.AudioSegment with controllable duration."""

    def __init__(self, duration_ms: int = 10000):
        self._duration_ms = duration_ms

    def __len__(self):
        return self._duration_ms

    def __getitem__(self, key):
        """Simulate slicing: audio[start:end]."""
        if isinstance(key, slice):
            start = key.start or 0
            stop = key.stop or self._duration_ms
            return FakeAudioSegment(duration_ms=stop - start)
        raise TypeError("Only slice indexing is supported")

    def fade_in(self, duration):
        return self

    def fade_out(self, duration):
        return self

    def export(self, path, format=None, bitrate=None):
        """Write a tiny placeholder file instead of real MP3 data."""
        with open(path, "wb") as fh:
            fh.write(b"\x00" * 16)


# ---------------------------------------------------------------------------
# Tests: SliceResult dataclass
# ---------------------------------------------------------------------------


class TestSliceResult:
    def test_fields(self):
        sr = SliceResult(
            output_dir="/tmp/out",
            manifest={"schemaVersion": "1.0"},
            voice_mapping={"provider": "transcript"},
            progress={"total": 5},
            line_count=5,
            failed_count=1,
        )
        assert sr.output_dir == "/tmp/out"
        assert sr.line_count == 5
        assert sr.failed_count == 1


# ---------------------------------------------------------------------------
# Tests: AudioSliceError
# ---------------------------------------------------------------------------


class TestAudioSliceError:
    def test_is_exception(self):
        err = AudioSliceError("bad timestamp")
        assert isinstance(err, Exception)
        assert str(err) == "bad timestamp"


# ---------------------------------------------------------------------------
# Tests: slice_and_export — basic slicing
# ---------------------------------------------------------------------------


class TestSliceAndExport:
    @patch("TranscriptGenerator.audio_slicer.AudioSegment")
    @patch("TranscriptGenerator.audio_slicer.make_timestamp", return_value="20260501T143022Z")
    def test_single_line_produces_mp3_and_manifests(self, mock_ts, mock_pydub):
        """A single Line item should produce one MP3 and all three JSON manifests."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_pydub.from_wav.return_value = FakeAudioSegment(duration_ms=10000)

            config = _make_config(audio_renders_base=tmpdir)
            slicer = AudioSlicer(config)

            line = _make_line_item(item_id="item001", character_id="char01")
            schema = _make_schema(lines=[line])
            timing_map = {"item001": (100, 3550)}

            result = slicer.slice_and_export("/fake/audio.wav", schema, timing_map)

            assert isinstance(result, SliceResult)
            assert result.line_count == 1
            assert result.failed_count == 0

            # Check output directory was created
            assert os.path.isdir(result.output_dir)

            # Check MP3 file exists
            mp3_path = os.path.join(result.output_dir, "item001.mp3")
            assert os.path.isfile(mp3_path)

            # Check all three JSON manifests exist
            assert os.path.isfile(os.path.join(result.output_dir, "render_manifest.json"))
            assert os.path.isfile(os.path.join(result.output_dir, "voice_mapping.json"))
            assert os.path.isfile(os.path.join(result.output_dir, "progress.json"))

    @patch("TranscriptGenerator.audio_slicer.AudioSegment")
    @patch("TranscriptGenerator.audio_slicer.make_timestamp", return_value="20260501T143022Z")
    def test_pause_items_are_skipped(self, mock_ts, mock_pydub):
        """Pause items should not produce MP3 files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_pydub.from_wav.return_value = FakeAudioSegment(duration_ms=10000)

            config = _make_config(audio_renders_base=tmpdir)
            slicer = AudioSlicer(config)

            line = _make_line_item(item_id="item001")
            pause = _make_pause_item(item_id="item002")
            schema = _make_schema(lines=[line], pauses=[pause])
            timing_map = {"item001": (0, 2000)}

            result = slicer.slice_and_export("/fake/audio.wav", schema, timing_map)

            # Only 1 line processed (pause skipped)
            assert result.line_count == 1
            assert result.failed_count == 0

            # No MP3 for the pause item
            pause_mp3 = os.path.join(result.output_dir, "item002.mp3")
            assert not os.path.isfile(pause_mp3)

    @patch("TranscriptGenerator.audio_slicer.AudioSegment")
    @patch("TranscriptGenerator.audio_slicer.make_timestamp", return_value="20260501T143022Z")
    def test_multiple_lines_all_sliced(self, mock_ts, mock_pydub):
        """Multiple Line items should each produce an MP3."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_pydub.from_wav.return_value = FakeAudioSegment(duration_ms=10000)

            config = _make_config(audio_renders_base=tmpdir)
            slicer = AudioSlicer(config)

            lines = [
                _make_line_item(item_id="item001", character_id="char01"),
                _make_line_item(item_id="item002", character_id="char02"),
                _make_line_item(item_id="item003", character_id="char01"),
            ]
            characters = [
                {"id": "char01", "name": "Speaker 1", "order": 1, "roleType": "principal"},
                {"id": "char02", "name": "Speaker 2", "order": 2, "roleType": "principal"},
            ]
            schema = _make_schema(lines=lines, characters=characters)
            timing_map = {
                "item001": (0, 2000),
                "item002": (2500, 5000),
                "item003": (5500, 8000),
            }

            result = slicer.slice_and_export("/fake/audio.wav", schema, timing_map)

            assert result.line_count == 3
            assert result.failed_count == 0

            for item_id in ["item001", "item002", "item003"]:
                mp3_path = os.path.join(result.output_dir, f"{item_id}.mp3")
                assert os.path.isfile(mp3_path)


# ---------------------------------------------------------------------------
# Tests: render_manifest.json structure
# ---------------------------------------------------------------------------


class TestRenderManifest:
    @patch("TranscriptGenerator.audio_slicer.AudioSegment")
    @patch("TranscriptGenerator.audio_slicer.make_timestamp", return_value="20260501T143022Z")
    def test_manifest_structure(self, mock_ts, mock_pydub):
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_pydub.from_wav.return_value = FakeAudioSegment(duration_ms=10000)

            config = _make_config(audio_renders_base=tmpdir, session_title="My Session")
            slicer = AudioSlicer(config)

            line = _make_line_item(item_id="item001", character_id="char01")
            schema = _make_schema(lines=[line])
            timing_map = {"item001": (100, 3550)}

            result = slicer.slice_and_export("/fake/audio.wav", schema, timing_map)
            manifest = result.manifest

            assert manifest["schemaVersion"] == "1.0"
            assert manifest["renderBatchId"] == "20260501T143022Z"
            assert manifest["provider"] == "transcript"
            assert manifest["scriptS3Key"] == "samples/my_session.json"
            assert manifest["voiceMappingKey"] == "samples/voice_mapping_transcript.json"
            assert manifest["lineScope"] is None
            assert "createdAt" in manifest
            assert "completedAt" in manifest
            assert "label" in manifest
            assert "Transcript" in manifest["label"]

    @patch("TranscriptGenerator.audio_slicer.AudioSegment")
    @patch("TranscriptGenerator.audio_slicer.make_timestamp", return_value="20260501T143022Z")
    def test_manifest_progress_section(self, mock_ts, mock_pydub):
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_pydub.from_wav.return_value = FakeAudioSegment(duration_ms=10000)

            config = _make_config(audio_renders_base=tmpdir)
            slicer = AudioSlicer(config)

            lines = [
                _make_line_item(item_id="item001"),
                _make_line_item(item_id="item002"),
            ]
            schema = _make_schema(lines=lines)
            timing_map = {"item001": (0, 2000), "item002": (3000, 5000)}

            result = slicer.slice_and_export("/fake/audio.wav", schema, timing_map)
            progress = result.manifest["progress"]

            assert progress["total"] == 2
            assert progress["completed"] == 2
            assert progress["failed"] == 0
            assert progress["percentComplete"] == 100.0

    @patch("TranscriptGenerator.audio_slicer.AudioSegment")
    @patch("TranscriptGenerator.audio_slicer.make_timestamp", return_value="20260501T143022Z")
    def test_manifest_lines_entry(self, mock_ts, mock_pydub):
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_pydub.from_wav.return_value = FakeAudioSegment(duration_ms=10000)

            config = _make_config(audio_renders_base=tmpdir)
            slicer = AudioSlicer(config)

            line = _make_line_item(item_id="item001", character_id="char01")
            schema = _make_schema(lines=[line])
            timing_map = {"item001": (100, 3550)}

            result = slicer.slice_and_export("/fake/audio.wav", schema, timing_map)
            lines = result.manifest["lines"]

            assert len(lines) == 1
            entry = lines[0]
            assert entry["itemId"] == "item001"
            assert entry["characterId"] == "char01"
            assert "item001.mp3" in entry["audioKey"]
            assert entry["durationMs"] == 3450  # 3550 - 100
            assert entry["status"] == "ok"
            assert entry["errorMessage"] is None


# ---------------------------------------------------------------------------
# Tests: voice_mapping.json structure
# ---------------------------------------------------------------------------


class TestVoiceMapping:
    @patch("TranscriptGenerator.audio_slicer.AudioSegment")
    @patch("TranscriptGenerator.audio_slicer.make_timestamp", return_value="20260501T143022Z")
    def test_voice_mapping_structure(self, mock_ts, mock_pydub):
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_pydub.from_wav.return_value = FakeAudioSegment(duration_ms=10000)

            characters = [
                {"id": "char01", "name": "Speaker 1", "order": 1, "roleType": "principal"},
                {"id": "char02", "name": "Speaker 2", "order": 2, "roleType": "principal"},
            ]
            config = _make_config(audio_renders_base=tmpdir)
            slicer = AudioSlicer(config)

            schema = _make_schema(
                lines=[_make_line_item(item_id="item001")],
                characters=characters,
            )
            timing_map = {"item001": (0, 2000)}

            result = slicer.slice_and_export("/fake/audio.wav", schema, timing_map)
            vm = result.voice_mapping

            assert vm["provider"] == "transcript"
            assert "generatedAt" in vm
            assert vm["approvalMode"] == "auto"
            assert "char01" in vm["mapping"]
            assert "char02" in vm["mapping"]

            char01 = vm["mapping"]["char01"]
            assert char01["characterName"] == "Speaker 1"
            assert char01["voiceId"] == "SPEAKER_00"
            assert char01["voiceName"] == "Speaker 1"
            assert "pyannote.audio" in char01["rationale"]
            assert char01["providerConfig"] is None

            char02 = vm["mapping"]["char02"]
            assert char02["characterName"] == "Speaker 2"
            assert char02["voiceId"] == "SPEAKER_01"


# ---------------------------------------------------------------------------
# Tests: progress.json structure and incremental updates
# ---------------------------------------------------------------------------


class TestProgress:
    @patch("TranscriptGenerator.audio_slicer.AudioSegment")
    @patch("TranscriptGenerator.audio_slicer.make_timestamp", return_value="20260501T143022Z")
    def test_progress_structure(self, mock_ts, mock_pydub):
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_pydub.from_wav.return_value = FakeAudioSegment(duration_ms=10000)

            config = _make_config(audio_renders_base=tmpdir)
            slicer = AudioSlicer(config)

            lines = [
                _make_line_item(item_id="item001"),
                _make_line_item(item_id="item002"),
            ]
            schema = _make_schema(lines=lines)
            timing_map = {"item001": (0, 2000), "item002": (3000, 5000)}

            result = slicer.slice_and_export("/fake/audio.wav", schema, timing_map)
            progress = result.progress

            assert progress["renderBatchId"] == "20260501T143022Z"
            assert progress["total"] == 2
            assert progress["completed"] == 2
            assert progress["failed"] == 0
            assert progress["percentComplete"] == 100.0
            assert "startedAt" in progress
            assert "lastUpdatedAt" in progress
            assert progress["lastItemId"] == "item002"

    @patch("TranscriptGenerator.audio_slicer.AudioSegment")
    @patch("TranscriptGenerator.audio_slicer.make_timestamp", return_value="20260501T143022Z")
    def test_progress_json_written_to_disk(self, mock_ts, mock_pydub):
        """progress.json should be written to disk and updated after each line."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_pydub.from_wav.return_value = FakeAudioSegment(duration_ms=10000)

            config = _make_config(audio_renders_base=tmpdir)
            slicer = AudioSlicer(config)

            lines = [_make_line_item(item_id="item001")]
            schema = _make_schema(lines=lines)
            timing_map = {"item001": (0, 2000)}

            result = slicer.slice_and_export("/fake/audio.wav", schema, timing_map)

            progress_path = os.path.join(result.output_dir, "progress.json")
            with open(progress_path, encoding="utf-8") as fh:
                on_disk = json.load(fh)

            assert on_disk["completed"] == 1
            assert on_disk["lastItemId"] == "item001"


# ---------------------------------------------------------------------------
# Tests: error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    @patch("TranscriptGenerator.audio_slicer.AudioSegment")
    @patch("TranscriptGenerator.audio_slicer.make_timestamp", return_value="20260501T143022Z")
    def test_out_of_bounds_timestamps_marked_error(self, mock_ts, mock_pydub):
        """Out-of-bounds timestamps should mark the line as error, not crash."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_pydub.from_wav.return_value = FakeAudioSegment(duration_ms=5000)

            config = _make_config(audio_renders_base=tmpdir)
            slicer = AudioSlicer(config)

            line = _make_line_item(item_id="item001")
            schema = _make_schema(lines=[line])
            # end_ms exceeds audio duration
            timing_map = {"item001": (0, 6000)}

            result = slicer.slice_and_export("/fake/audio.wav", schema, timing_map)

            assert result.failed_count == 1
            assert result.line_count == 1

            error_line = result.manifest["lines"][0]
            assert error_line["status"] == "error"
            assert error_line["errorMessage"] is not None
            assert error_line["durationMs"] is None

    @patch("TranscriptGenerator.audio_slicer.AudioSegment")
    @patch("TranscriptGenerator.audio_slicer.make_timestamp", return_value="20260501T143022Z")
    def test_missing_timing_data_marked_error(self, mock_ts, mock_pydub):
        """Missing timing data for a line should mark it as error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_pydub.from_wav.return_value = FakeAudioSegment(duration_ms=10000)

            config = _make_config(audio_renders_base=tmpdir)
            slicer = AudioSlicer(config)

            line = _make_line_item(item_id="item001")
            schema = _make_schema(lines=[line])
            timing_map = {}  # no timing for item001

            result = slicer.slice_and_export("/fake/audio.wav", schema, timing_map)

            assert result.failed_count == 1
            error_line = result.manifest["lines"][0]
            assert error_line["status"] == "error"

    @patch("TranscriptGenerator.audio_slicer.AudioSegment")
    @patch("TranscriptGenerator.audio_slicer.make_timestamp", return_value="20260501T143022Z")
    def test_error_continues_with_other_lines(self, mock_ts, mock_pydub):
        """One failed line should not prevent other lines from being sliced."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_pydub.from_wav.return_value = FakeAudioSegment(duration_ms=5000)

            config = _make_config(audio_renders_base=tmpdir)
            slicer = AudioSlicer(config)

            lines = [
                _make_line_item(item_id="item001"),
                _make_line_item(item_id="item002"),
            ]
            schema = _make_schema(lines=lines)
            # item001 out of bounds, item002 valid
            timing_map = {
                "item001": (0, 6000),
                "item002": (1000, 3000),
            }

            result = slicer.slice_and_export("/fake/audio.wav", schema, timing_map)

            assert result.failed_count == 1
            assert result.line_count == 2

            manifest_lines = result.manifest["lines"]
            assert manifest_lines[0]["status"] == "error"
            assert manifest_lines[1]["status"] == "ok"

    @patch("TranscriptGenerator.audio_slicer.AudioSegment")
    @patch("TranscriptGenerator.audio_slicer.make_timestamp", return_value="20260501T143022Z")
    def test_negative_start_ms_marked_error(self, mock_ts, mock_pydub):
        """Negative start_ms should be treated as out-of-bounds."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_pydub.from_wav.return_value = FakeAudioSegment(duration_ms=10000)

            config = _make_config(audio_renders_base=tmpdir)
            slicer = AudioSlicer(config)

            line = _make_line_item(item_id="item001")
            schema = _make_schema(lines=[line])
            timing_map = {"item001": (-100, 2000)}

            result = slicer.slice_and_export("/fake/audio.wav", schema, timing_map)

            assert result.failed_count == 1
            assert result.manifest["lines"][0]["status"] == "error"


# ---------------------------------------------------------------------------
# Tests: output directory structure
# ---------------------------------------------------------------------------


class TestOutputDirectory:
    @patch("TranscriptGenerator.audio_slicer.AudioSegment")
    @patch("TranscriptGenerator.audio_slicer.make_timestamp", return_value="20260501T143022Z")
    def test_output_dir_uses_slug_and_timestamp(self, mock_ts, mock_pydub):
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_pydub.from_wav.return_value = FakeAudioSegment(duration_ms=10000)

            config = _make_config(
                audio_renders_base=tmpdir,
                session_title="My Great Session",
            )
            slicer = AudioSlicer(config)

            schema = _make_schema(lines=[_make_line_item()])
            timing_map = {"item001": (0, 2000)}

            result = slicer.slice_and_export("/fake/audio.wav", schema, timing_map)

            expected_dir = os.path.join(tmpdir, "my_great_session", "20260501T143022Z")
            assert result.output_dir == expected_dir
            assert os.path.isdir(expected_dir)


# ---------------------------------------------------------------------------
# Tests: overlapping lines
# ---------------------------------------------------------------------------


class TestOverlappingLines:
    @patch("TranscriptGenerator.audio_slicer.AudioSegment")
    @patch("TranscriptGenerator.audio_slicer.make_timestamp", return_value="20260501T143022Z")
    def test_overlapping_lines_both_get_full_audio(self, mock_ts, mock_pydub):
        """Two overlapping lines should both produce MP3s with their full time ranges."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_pydub.from_wav.return_value = FakeAudioSegment(duration_ms=10000)

            config = _make_config(audio_renders_base=tmpdir)
            slicer = AudioSlicer(config)

            lines = [
                _make_line_item(item_id="item001", character_id="char01"),
                _make_line_item(item_id="item002", character_id="char02"),
            ]
            characters = [
                {"id": "char01", "name": "Speaker 1", "order": 1, "roleType": "principal"},
                {"id": "char02", "name": "Speaker 2", "order": 2, "roleType": "principal"},
            ]
            schema = _make_schema(lines=lines, characters=characters)
            # Overlapping time ranges
            timing_map = {
                "item001": (1000, 4000),
                "item002": (2000, 5000),
            }

            result = slicer.slice_and_export("/fake/audio.wav", schema, timing_map)

            assert result.line_count == 2
            assert result.failed_count == 0

            # Both MP3s should exist
            assert os.path.isfile(os.path.join(result.output_dir, "item001.mp3"))
            assert os.path.isfile(os.path.join(result.output_dir, "item002.mp3"))

            # Both should have correct durations
            manifest_lines = result.manifest["lines"]
            assert manifest_lines[0]["durationMs"] == 3000  # 4000 - 1000
            assert manifest_lines[1]["durationMs"] == 3000  # 5000 - 2000
