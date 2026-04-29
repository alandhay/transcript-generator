"""Audio slicer for per-line MP3 extraction and ecosystem manifest generation.

Slices the raw session recording into per-line MP3 files using pydub,
and generates render_manifest.json, voice_mapping.json, and progress.json
for integration with the audio-renders ecosystem.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

from pydub import AudioSegment

from TranscriptGenerator.config import SessionConfig
from TranscriptGenerator.utils import make_timestamp, slugify


class AudioSliceError(Exception):
    """Raised when a specific line cannot be sliced (e.g. timestamps out of bounds)."""


@dataclass
class SliceResult:
    """Result of slicing audio into per-line MP3s.

    Attributes:
        output_dir: Path to the directory containing the sliced MP3s.
        manifest: The render_manifest.json dict.
        voice_mapping: The voice_mapping.json dict.
        progress: The progress.json dict.
        line_count: Total number of Line items processed.
        failed_count: Number of lines that failed to slice.
    """

    output_dir: str
    manifest: dict
    voice_mapping: dict
    progress: dict
    line_count: int
    failed_count: int


class AudioSlicer:
    """Slices session audio into per-line MP3s and generates ecosystem manifests.

    Args:
        config: Session configuration providing output paths and session title.
    """

    def __init__(self, config: SessionConfig) -> None:
        self._config = config

    def slice_and_export(
        self,
        wav_path: str,
        schema: dict,
        timing_map: dict[str, tuple[int, int]],
    ) -> SliceResult:
        """Slice audio into per-line MP3s and generate ecosystem manifests.

        Args:
            wav_path: Path to the raw session WAV file.
            schema: ScriptSchemaV9-compliant dict (with items and characters).
            timing_map: Mapping of item_id -> (start_ms, end_ms).

        Returns:
            A ``SliceResult`` with output directory, manifests, and counters.
        """
        timestamp = make_timestamp()
        script_slug = slugify(self._config.session_title)
        output_dir = os.path.join(
            self._config.audio_renders_base, script_slug, timestamp
        )
        os.makedirs(output_dir, exist_ok=True)

        # Load the full WAV recording
        full_audio = AudioSegment.from_wav(wav_path)
        audio_duration_ms = len(full_audio)

        # Collect Line items from the schema
        line_items = [
            item for item in schema.get("items", []) if item.get("type") == "line"
        ]
        total_lines = len(line_items)

        # Build character lookup from schema
        characters = {
            ch["id"]: ch for ch in schema.get("characters", [])
        }

        # Initialise timestamps for manifests
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # Initialise progress.json
        progress = self._init_progress(timestamp, total_lines, now_iso)
        self._write_json(os.path.join(output_dir, "progress.json"), progress)

        # Build voice_mapping.json
        voice_mapping = self._build_voice_mapping(schema, now_iso)
        self._write_json(
            os.path.join(output_dir, "voice_mapping.json"), voice_mapping
        )

        # Slice each line and build manifest lines
        manifest_lines: list[dict] = []
        completed = 0
        failed = 0

        for item in line_items:
            item_id = item["id"]
            character_id = item.get("characterId", "")
            audio_key = os.path.join(output_dir, f"{item_id}.mp3")

            try:
                timing = timing_map.get(item_id)
                if timing is None:
                    raise AudioSliceError(
                        f"No timing data for item '{item_id}'"
                    )

                start_ms, end_ms = timing

                if start_ms < 0 or end_ms > audio_duration_ms or start_ms >= end_ms:
                    raise AudioSliceError(
                        f"Timestamps out of bounds for item '{item_id}': "
                        f"start_ms={start_ms}, end_ms={end_ms}, "
                        f"audio_duration_ms={audio_duration_ms}"
                    )

                # Slice and apply fades
                segment = full_audio[start_ms:end_ms]
                segment = segment.fade_in(5).fade_out(5)

                # Export as MP3 at 192kbps CBR
                segment.export(audio_key, format="mp3", bitrate="192k")

                duration_ms = len(segment)
                manifest_lines.append({
                    "itemId": item_id,
                    "characterId": character_id,
                    "audioKey": audio_key,
                    "durationMs": duration_ms,
                    "status": "ok",
                    "errorMessage": None,
                })
                completed += 1

            except AudioSliceError as exc:
                manifest_lines.append({
                    "itemId": item_id,
                    "characterId": character_id,
                    "audioKey": audio_key,
                    "durationMs": None,
                    "status": "error",
                    "errorMessage": str(exc),
                })
                failed += 1

            # Update progress after each line
            progress["completed"] = completed
            progress["failed"] = failed
            progress["percentComplete"] = round(
                (completed + failed) / total_lines * 100.0, 1
            ) if total_lines > 0 else 0.0
            progress["lastUpdatedAt"] = datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
            progress["lastItemId"] = item_id
            self._write_json(os.path.join(output_dir, "progress.json"), progress)

        # Build completed_at timestamp
        completed_at_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # Build render_manifest.json
        manifest = self._build_manifest(
            timestamp=timestamp,
            script_slug=script_slug,
            now_iso=now_iso,
            completed_at_iso=completed_at_iso,
            total_lines=total_lines,
            completed=completed,
            failed=failed,
            manifest_lines=manifest_lines,
        )
        self._write_json(
            os.path.join(output_dir, "render_manifest.json"), manifest
        )

        return SliceResult(
            output_dir=output_dir,
            manifest=manifest,
            voice_mapping=voice_mapping,
            progress=progress,
            line_count=total_lines,
            failed_count=failed,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _init_progress(
        self, render_batch_id: str, total: int, now_iso: str
    ) -> dict:
        """Create the initial progress.json dict."""
        return {
            "renderBatchId": render_batch_id,
            "total": total,
            "completed": 0,
            "failed": 0,
            "percentComplete": 0.0,
            "etaSeconds": None,
            "startedAt": now_iso,
            "lastUpdatedAt": now_iso,
            "lastItemId": None,
        }

    def _build_voice_mapping(self, schema: dict, now_iso: str) -> dict:
        """Build the voice_mapping.json dict from schema characters."""
        mapping: dict[str, dict] = {}
        characters = schema.get("characters", [])

        for idx, char in enumerate(characters):
            char_id = char["id"]
            char_name = char.get("name", f"Speaker {idx + 1}")
            speaker_label = f"SPEAKER_{idx:02d}"
            mapping[char_id] = {
                "characterName": char_name,
                "voiceId": speaker_label,
                "voiceName": char_name,
                "rationale": (
                    f"Detected via pyannote.audio diarization — "
                    f"speaker {idx + 1} identified"
                ),
                "providerConfig": None,
            }

        return {
            "provider": "transcript",
            "generatedAt": now_iso,
            "approvalMode": "auto",
            "mapping": mapping,
        }

    def _build_manifest(
        self,
        timestamp: str,
        script_slug: str,
        now_iso: str,
        completed_at_iso: str,
        total_lines: int,
        completed: int,
        failed: int,
        manifest_lines: list[dict],
    ) -> dict:
        """Build the render_manifest.json dict."""
        percent = round(
            (completed + failed) / total_lines * 100.0, 1
        ) if total_lines > 0 else 100.0

        # Format the label date
        created_dt = datetime.strptime(now_iso, "%Y-%m-%dT%H:%M:%SZ")
        label_date = created_dt.strftime("%d %b %Y")

        return {
            "schemaVersion": "1.0",
            "renderBatchId": timestamp,
            "scriptS3Key": f"samples/{script_slug}.json",
            "provider": "transcript",
            "voiceMappingKey": f"samples/voice_mapping_transcript.json",
            "createdAt": now_iso,
            "completedAt": completed_at_iso,
            "label": f"Transcript — full script — {label_date}",
            "lineScope": None,
            "progress": {
                "total": total_lines,
                "completed": completed,
                "failed": failed,
                "percentComplete": percent,
            },
            "lines": manifest_lines,
        }

    @staticmethod
    def _write_json(path: str, data: dict) -> None:
        """Write a dict to a JSON file with indent=2."""
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
