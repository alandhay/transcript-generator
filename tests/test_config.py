"""Tests for TranscriptGenerator.config — SessionConfig validation logic."""

import pytest

from TranscriptGenerator.config import SessionConfig


# ---------------------------------------------------------------------------
# Default construction
# ---------------------------------------------------------------------------


class TestSessionConfigDefaults:
    """Verify that default values match the spec."""

    def test_default_silence_threshold(self):
        cfg = SessionConfig()
        assert cfg.silence_threshold_s == 5.0

    def test_default_audio_device(self):
        cfg = SessionConfig()
        assert cfg.audio_device is None

    def test_default_output_path(self):
        cfg = SessionConfig()
        assert cfg.output_path == "output.json"

    def test_default_language_hint(self):
        cfg = SessionConfig()
        assert cfg.language_hint is None

    def test_default_session_title(self):
        cfg = SessionConfig()
        assert cfg.session_title == "Untitled Session"

    def test_default_audio_renders_base(self):
        cfg = SessionConfig()
        assert cfg.audio_renders_base == "audio-renders/samples"

    def test_default_sample_rate(self):
        cfg = SessionConfig()
        assert cfg.sample_rate == 16000

    def test_default_bit_depth(self):
        cfg = SessionConfig()
        assert cfg.bit_depth == 16


# ---------------------------------------------------------------------------
# Validation — valid configs
# ---------------------------------------------------------------------------


class TestSessionConfigValidation:
    """Verify validate() returns empty list for valid configs."""

    def test_defaults_are_valid(self):
        assert SessionConfig().validate() == []

    def test_custom_valid_config(self):
        cfg = SessionConfig(
            silence_threshold_s=10.0,
            audio_device="USB Mic",
            output_path="transcript.json",
            language_hint="en",
            session_title="Act 1 Read-through",
            audio_renders_base="renders/out",
            sample_rate=44100,
            bit_depth=24,
        )
        assert cfg.validate() == []

    def test_silence_threshold_lower_bound(self):
        cfg = SessionConfig(silence_threshold_s=1.0)
        assert cfg.validate() == []

    def test_silence_threshold_upper_bound(self):
        cfg = SessionConfig(silence_threshold_s=60.0)
        assert cfg.validate() == []

    def test_sample_rate_one(self):
        cfg = SessionConfig(sample_rate=1)
        assert cfg.validate() == []


# ---------------------------------------------------------------------------
# Validation — invalid configs
# ---------------------------------------------------------------------------


class TestSessionConfigInvalid:
    """Verify validate() catches out-of-range values."""

    def test_silence_threshold_below_min(self):
        cfg = SessionConfig(silence_threshold_s=0.5)
        errors = cfg.validate()
        assert len(errors) == 1
        assert "silence_threshold_s" in errors[0]

    def test_silence_threshold_above_max(self):
        cfg = SessionConfig(silence_threshold_s=61.0)
        errors = cfg.validate()
        assert len(errors) == 1
        assert "silence_threshold_s" in errors[0]

    def test_silence_threshold_negative(self):
        cfg = SessionConfig(silence_threshold_s=-1.0)
        errors = cfg.validate()
        assert len(errors) == 1
        assert "silence_threshold_s" in errors[0]

    def test_silence_threshold_zero(self):
        cfg = SessionConfig(silence_threshold_s=0.0)
        errors = cfg.validate()
        assert len(errors) == 1
        assert "silence_threshold_s" in errors[0]

    def test_empty_output_path(self):
        cfg = SessionConfig(output_path="")
        errors = cfg.validate()
        assert len(errors) == 1
        assert "output_path" in errors[0]

    def test_sample_rate_zero(self):
        cfg = SessionConfig(sample_rate=0)
        errors = cfg.validate()
        assert len(errors) == 1
        assert "sample_rate" in errors[0]

    def test_sample_rate_negative(self):
        cfg = SessionConfig(sample_rate=-8000)
        errors = cfg.validate()
        assert len(errors) == 1
        assert "sample_rate" in errors[0]

    def test_multiple_errors(self):
        cfg = SessionConfig(
            silence_threshold_s=0.1,
            output_path="",
            sample_rate=-1,
        )
        errors = cfg.validate()
        assert len(errors) == 3
        fields_mentioned = " ".join(errors)
        assert "silence_threshold_s" in fields_mentioned
        assert "output_path" in fields_mentioned
        assert "sample_rate" in fields_mentioned

    def test_error_messages_are_descriptive(self):
        cfg = SessionConfig(silence_threshold_s=100.0)
        errors = cfg.validate()
        assert len(errors) == 1
        # Should mention the actual value and the valid range
        assert "100.0" in errors[0]
        assert "1.0" in errors[0]
        assert "60.0" in errors[0]
