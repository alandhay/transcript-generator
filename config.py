"""Session configuration dataclass and validation logic.

Defines SessionConfig with all tuneable parameters (silence threshold,
audio device, output path, language hint, session title, sample rate, etc.)
and a validate() method that returns descriptive error messages.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SessionConfig:
    """Configuration for a single recording session.

    Attributes:
        silence_threshold_s: Duration in seconds of continuous silence that
            terminates a session. Must be in [1.0, 60.0].
        audio_device: Name of the audio input device, or None for system default.
        output_path: File path for the ScriptSchemaV9 JSON output. Must be non-empty.
        language_hint: Optional BCP-47 language code (e.g. "en", "fr") passed to
            the transcription engine.
        session_title: Human-readable title for the session.
        audio_renders_base: Base directory for audio-renders ecosystem output.
        sample_rate: Audio sample rate in Hz. Must be > 0.
        bit_depth: Audio bit depth (e.g. 16, 24).
    """

    silence_threshold_s: float = 5.0
    audio_device: str | None = None
    output_path: str = "output.json"
    language_hint: str | None = None
    session_title: str = "Untitled Session"
    audio_renders_base: str = "audio-renders/samples"
    sample_rate: int = 16000
    bit_depth: int = 16

    def validate(self) -> list[str]:
        """Validate configuration values and return error messages.

        Returns:
            A list of human-readable error strings. An empty list means the
            configuration is valid.
        """
        errors: list[str] = []

        if not (1.0 <= self.silence_threshold_s <= 60.0):
            errors.append(
                f"silence_threshold_s must be between 1.0 and 60.0, "
                f"got {self.silence_threshold_s}"
            )

        if not self.output_path:
            errors.append("output_path must be a non-empty string")

        if self.sample_rate <= 0:
            errors.append(
                f"sample_rate must be greater than 0, got {self.sample_rate}"
            )

        return errors
