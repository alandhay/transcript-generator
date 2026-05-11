"""CLI entry point for the Transcript Generator.

Parses command-line arguments, builds a SessionConfig, validates it,
and orchestrates the full capture → transcribe → diarize → emit pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from TranscriptGenerator.audio_capture import AudioCaptureModule, AudioDeviceError
from TranscriptGenerator.audio_slicer import AudioSlicer
from TranscriptGenerator.config import SessionConfig
from TranscriptGenerator.diarization_engine import DiarizationEngine, DiarizationError
from TranscriptGenerator.events import (
    EventBus,
    LineTranscribedEvent,
    SessionTerminatedEvent,
    SilenceProgressEvent,
    SpeakerDetectedEvent,
)
from TranscriptGenerator.models import LineSegment, PauseSegment
from TranscriptGenerator.schema_emitter import SchemaEmitter
from TranscriptGenerator.segment_merger import SegmentMerger
from TranscriptGenerator.speaker_profile import SpeakerProfile
from TranscriptGenerator.transcription_engine import TranscriptionEngine, TranscriptionError
from TranscriptGenerator.utils import make_character_id

import numpy as np


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="transcript-generator",
        description="Capture live microphone audio, transcribe with speaker diarization, "
        "and produce ScriptSchemaV9-compliant JSON plus audio-renders artifacts.",
    )
    parser.add_argument(
        "--silence-threshold",
        type=float,
        default=5.0,
        help="Seconds of continuous silence before session terminates (default: 5.0)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Audio input device name (default: system default)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output.json",
        help="Output file path for ScriptSchemaV9 JSON (default: output.json)",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="BCP-47 language hint, e.g. 'en', 'fr' (default: auto-detect)",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Untitled Session",
        help="Session title for the output metadata (default: 'Untitled Session')",
    )
    parser.add_argument(
        "--audio-renders-base",
        type=str,
        default="audio-renders/samples",
        help="Base directory for audio-renders ecosystem output (default: audio-renders/samples)",
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default=None,
        help="Path to a pre-recorded WAV file to process instead of capturing from microphone",
    )
    parser.add_argument(
        "--model-size",
        type=str,
        default="large-v3",
        help="Whisper model size: tiny, base, small, medium, large-v3 (default: large-v3)",
    )
    return parser


def _build_config(args: argparse.Namespace) -> SessionConfig:
    """Build a SessionConfig from parsed CLI arguments."""
    return SessionConfig(
        silence_threshold_s=args.silence_threshold,
        audio_device=args.device,
        output_path=args.output,
        language_hint=args.language,
        session_title=args.title,
        audio_renders_base=args.audio_renders_base,
    )


# ---------------------------------------------------------------------------
# Event handlers — all output goes to stderr so stdout stays clean for piping
# ---------------------------------------------------------------------------


def _on_line_transcribed(event: LineTranscribedEvent) -> None:
    """Print transcribed line with speaker label to stderr."""
    print(
        f"[{event.speaker_label}] {event.text}",
        file=sys.stderr,
    )


def _on_speaker_detected(event: SpeakerDetectedEvent) -> None:
    """Print speaker detection update to stderr."""
    print(
        f"Speaker detected: {event.new_speaker_label} "
        f"(total: {event.speaker_count})",
        file=sys.stderr,
    )


def _on_silence_progress(event: SilenceProgressEvent) -> None:
    """Print silence progress to stderr."""
    pct = min(event.current_silence_s / event.threshold_s * 100.0, 100.0)
    bar_len = 20
    filled = int(bar_len * pct / 100.0)
    bar = "█" * filled + "░" * (bar_len - filled)
    print(
        f"\rSilence: {bar} {pct:5.1f}% ({event.current_silence_s:.1f}s / {event.threshold_s:.1f}s)",
        end="",
        file=sys.stderr,
    )


def _on_session_terminated(event: SessionTerminatedEvent) -> None:
    """Print session termination info to stderr."""
    print(file=sys.stderr)  # newline after progress bar
    print(
        f"Session terminated: {event.reason} "
        f"(duration: {event.total_duration_s:.1f}s)",
        file=sys.stderr,
    )


# ---------------------------------------------------------------------------
# Schema validation helper
# ---------------------------------------------------------------------------


def _find_schema_path() -> str | None:
    """Locate the ScriptSchemaV9.json file.

    Searches relative to the workspace: looks for Schema/ScriptSchemaV9.json
    starting from the TranscriptGenerator package directory and walking up
    through parent directories, checking subdirectories up to 3 levels deep.
    """
    search_roots = [
        Path(__file__).resolve().parent,  # TranscriptGenerator/
        Path.cwd(),
    ]

    for root in search_roots:
        # Walk up to 5 levels looking for Schema/ScriptSchemaV9.json
        current = root
        for _ in range(6):
            candidate = current / "Schema" / "ScriptSchemaV9.json"
            if candidate.is_file():
                return str(candidate)
            # Check subdirectories up to 3 levels deep
            try:
                for child in current.iterdir():
                    if not child.is_dir() or child.name.startswith("."):
                        continue
                    candidate = child / "Schema" / "ScriptSchemaV9.json"
                    if candidate.is_file():
                        return str(candidate)
                    for grandchild in child.iterdir():
                        if not grandchild.is_dir() or grandchild.name.startswith("."):
                            continue
                        candidate = grandchild / "Schema" / "ScriptSchemaV9.json"
                        if candidate.is_file():
                            return str(candidate)
            except PermissionError:
                pass
            parent = current.parent
            if parent == current:
                break  # reached filesystem root
            current = parent

    return None


def _validate_output(schema_dict: dict) -> list[str]:
    """Validate the output dict against ScriptSchemaV9 JSON schema.

    Returns a list of validation error messages (empty = valid).
    """
    try:
        import jsonschema
    except ImportError:
        return ["jsonschema is not installed — skipping validation"]

    schema_path = _find_schema_path()
    if schema_path is None:
        return ["ScriptSchemaV9.json not found — skipping validation"]

    with open(schema_path, "r", encoding="utf-8") as fh:
        json_schema = json.load(fh)

    errors: list[str] = []
    try:
        jsonschema.validate(instance=schema_dict, schema=json_schema)
    except jsonschema.ValidationError as exc:
        errors.append(f"Schema validation error: {exc.message}")
    except jsonschema.SchemaError as exc:
        errors.append(f"Schema definition error: {exc.message}")

    return errors


# ---------------------------------------------------------------------------
# Graceful degradation helpers
# ---------------------------------------------------------------------------


def _make_fallback_profiles() -> list[SpeakerProfile]:
    """Create a single 'Speaker 1' profile for when diarization fails."""
    return [
        SpeakerProfile(
            speaker_label="SPEAKER_00",
            character_id=make_character_id(1),
            display_name="Speaker 1",
            order=1,
            centroid_embedding=np.zeros(256),
            segment_count=0,
            total_duration_s=0.0,
        )
    ]


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    """Run the Transcript Generator pipeline.

    Parameters
    ----------
    argv:
        Command-line arguments.  Defaults to ``sys.argv[1:]`` when *None*.
    """
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    # ---- Build and validate config ----
    config = _build_config(args)
    errors = config.validate()
    if errors:
        for err in errors:
            print(f"Configuration error: {err}", file=sys.stderr)
        sys.exit(1)

    # ---- Set up EventBus with stderr handlers ----
    event_bus = EventBus()
    event_bus.subscribe(LineTranscribedEvent, _on_line_transcribed)
    event_bus.subscribe(SpeakerDetectedEvent, _on_speaker_detected)
    event_bus.subscribe(SilenceProgressEvent, _on_silence_progress)
    event_bus.subscribe(SessionTerminatedEvent, _on_session_terminated)

    # ---- Acquire audio (from file or microphone) ----
    if args.input_file:
        # File-based input mode: load a pre-recorded WAV
        wav_path = args.input_file
        if not os.path.isfile(wav_path):
            print(f"Input file not found: {wav_path}", file=sys.stderr)
            sys.exit(1)

        print(f"Loading audio from {wav_path}…", file=sys.stderr)
        try:
            import soundfile as sf

            audio_data, file_sr = sf.read(wav_path, dtype="float32")
        except ImportError:
            # Fallback to wave module (PCM only)
            import wave as _wave

            with _wave.open(wav_path, "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                file_sr = wf.getframerate()
                n_frames = wf.getnframes()
                raw_bytes = wf.readframes(n_frames)

            if sampwidth == 2:
                audio_data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 4:
                audio_data = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                print(f"Unsupported bit depth: {sampwidth * 8}-bit", file=sys.stderr)
                sys.exit(1)

            if n_channels > 1:
                audio_data = audio_data.reshape(-1, n_channels)

        # Convert to mono if multi-channel
        if audio_data.ndim > 1:
            audio_data = audio_data[:, 0]

        full_audio = audio_data.astype(np.float32)

        # Resample to config.sample_rate if needed
        if file_sr != config.sample_rate:
            print(
                f"Resampling from {file_sr}Hz to {config.sample_rate}Hz…",
                file=sys.stderr,
            )
            from scipy.signal import resample

            num_samples = int(len(full_audio) * config.sample_rate / file_sr)
            full_audio = resample(full_audio, num_samples).astype(np.float32)

        duration_s = len(full_audio) / config.sample_rate
        print(
            f"Loaded {duration_s:.1f}s of audio ({config.sample_rate}Hz mono).",
            file=sys.stderr,
        )

        # Save as 16kHz 16-bit WAV for the audio slicer
        wav_dir = tempfile.mkdtemp(prefix="transcript_")
        wav_path = os.path.join(wav_dir, "session.wav")
        int16_audio = np.clip(full_audio * 32767, -32768, 32767).astype(np.int16)
        import wave as _wave

        with _wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(config.sample_rate)
            wf.writeframes(int16_audio.tobytes())
        print(f"Converted WAV saved to {wav_path}", file=sys.stderr)
    else:
        # Live microphone capture mode
        print("Starting audio capture…", file=sys.stderr)
        try:
            capture = AudioCaptureModule(config, event_bus)
            capture.start()
        except AudioDeviceError as exc:
            print(f"Audio device error: {exc}", file=sys.stderr)
            sys.exit(1)

        # Wait for the capture to finish (silence threshold or manual stop).
        import time

        while capture.is_active:
            time.sleep(0.1)

        full_audio = capture.get_full_audio()
        if full_audio.size == 0:
            print("No audio captured — exiting.", file=sys.stderr)
            sys.exit(1)

        wav_path = os.path.join(tempfile.mkdtemp(prefix="transcript_"), "session.wav")
        capture.save_wav(wav_path)
        print(f"Session audio saved to {wav_path}", file=sys.stderr)

    # ---- Transcription ----
    print("Transcribing audio…", file=sys.stderr)
    try:
        transcription_engine = TranscriptionEngine(
            model_size=args.model_size,
            language=config.language_hint,
        )
        words = transcription_engine.transcribe(full_audio)
    except TranscriptionError as exc:
        print(f"Transcription error: {exc}", file=sys.stderr)
        # Graceful degradation: produce an "[inaudible]" line
        words = []

    if not words:
        print(
            "Warning: No words transcribed — output will contain [inaudible] lines.",
            file=sys.stderr,
        )

    # ---- Diarization (post-hoc on full audio) ----
    print("Running speaker diarization…", file=sys.stderr)
    try:
        diarization_engine = DiarizationEngine()
        diarization_result = diarization_engine.diarize(
            full_audio, sample_rate=config.sample_rate
        )
        profiles = diarization_engine.get_speaker_profiles()
        print(
            f"Diarization complete: {diarization_result.speaker_count} speaker(s) detected.",
            file=sys.stderr,
        )
    except DiarizationError as exc:
        # Graceful degradation: single speaker fallback
        print(
            f"Diarization failed ({exc}) — falling back to single speaker.",
            file=sys.stderr,
        )
        from TranscriptGenerator.models import DiarizationResult, DiarizedSegment

        # Attribute all audio to a single speaker
        audio_duration_s = len(full_audio) / config.sample_rate
        diarization_result = DiarizationResult(
            segments=[
                DiarizedSegment(
                    speaker_label="SPEAKER_00",
                    start_s=0.0,
                    end_s=audio_duration_s,
                )
            ],
            speaker_count=1,
            overlap_regions=[],
        )
        profiles = _make_fallback_profiles()

    # ---- Handle empty transcription with [inaudible] ----
    if not words:
        from TranscriptGenerator.models import WordTimestamp

        audio_duration_s = len(full_audio) / config.sample_rate
        words = [
            WordTimestamp(
                word="[inaudible]",
                start_s=0.0,
                end_s=audio_duration_s,
                confidence=0.0,
            )
        ]

    # ---- Segment merging ----
    print("Merging transcription and diarization segments…", file=sys.stderr)
    merger = SegmentMerger()
    segments = merger.merge(words, diarization_result)

    # ---- Schema emission ----
    print("Generating ScriptSchemaV9 output…", file=sys.stderr)
    emitter = SchemaEmitter(config)
    schema_dict = emitter.emit(segments, profiles, wav_path)

    # ---- Write output JSON ----
    emitter.write(schema_dict, config.output_path)
    print(f"Schema written to {config.output_path}", file=sys.stderr)

    # ---- Build timing map for audio slicer ----
    timing_map: dict[str, tuple[int, int]] = {}
    seg_index = 0
    for item in schema_dict.get("items", []):
        if seg_index < len(segments):
            seg = segments[seg_index]
            if item.get("type") == "line" and isinstance(seg, LineSegment):
                start_ms = int(seg.start_s * 1000)
                end_ms = int(seg.end_s * 1000)
                timing_map[item["id"]] = (start_ms, end_ms)
            seg_index += 1

    # ---- Audio slicing ----
    print("Slicing audio into per-line MP3s…", file=sys.stderr)
    try:
        slicer = AudioSlicer(config)
        slice_result = slicer.slice_and_export(wav_path, schema_dict, timing_map)
        print(
            f"Audio slicing complete: {slice_result.line_count} lines, "
            f"{slice_result.failed_count} failed. Output: {slice_result.output_dir}",
            file=sys.stderr,
        )
    except Exception as exc:
        # Graceful degradation: audio slice failure is non-fatal
        print(
            f"Audio slicing failed: {exc}",
            file=sys.stderr,
        )

    # ---- Validate output against ScriptSchemaV9 ----
    print("Validating output…", file=sys.stderr)
    validation_errors = _validate_output(schema_dict)
    if validation_errors:
        for verr in validation_errors:
            print(f"  {verr}", file=sys.stderr)
    else:
        print("Output validates against ScriptSchemaV9.", file=sys.stderr)

    # ---- Summary ----
    item_count = len(schema_dict.get("items", []))
    char_count = len(schema_dict.get("characters", []))
    status = schema_dict.get("extractionStatus", "unknown")
    print(
        f"\nDone. {item_count} items, {char_count} character(s), "
        f"extraction status: {status}.",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
