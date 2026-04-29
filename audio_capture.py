"""Audio capture module for real-time microphone streaming.

Opens the system microphone via sounddevice, streams PCM 16kHz/16-bit audio,
monitors silence duration, and terminates the session when the configurable
silence threshold is exceeded.
"""

from __future__ import annotations

import struct
import threading
import time
import wave
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import sounddevice as sd

from TranscriptGenerator.config import SessionConfig
from TranscriptGenerator.events import (
    EventBus,
    SessionTerminatedEvent,
    SilenceProgressEvent,
)


class AudioDeviceError(Exception):
    """Raised when the audio input device is unavailable or access is denied."""


# RMS threshold below which audio is considered silence.
_DEFAULT_NOISE_FLOOR_RMS = 0.01

# How often (in seconds) the silence-monitoring thread checks and emits events.
_SILENCE_MONITOR_INTERVAL_S = 0.5


class AudioCaptureModule:
    """Captures live microphone audio via *sounddevice* and monitors silence.

    Parameters
    ----------
    config:
        Session configuration (sample rate, silence threshold, device, …).
    event_bus:
        Event bus used to emit ``SilenceProgressEvent`` and
        ``SessionTerminatedEvent``.
    """

    def __init__(self, config: SessionConfig, event_bus: EventBus) -> None:
        self._config = config
        self._event_bus = event_bus

        # Audio buffer — list of numpy float32 chunks appended by the callback.
        self._chunks: list[np.ndarray] = []
        self._lock = threading.Lock()

        # Silence tracking (updated inside the audio callback).
        self._silence_duration_s: float = 0.0
        self._noise_floor_rms: float = _DEFAULT_NOISE_FLOOR_RMS

        # Stream state.
        self._stream: sd.InputStream | None = None
        self._active: bool = False
        self._start_time: float | None = None

        # Background silence-monitor thread.
        self._monitor_thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Open the microphone and begin streaming PCM audio.

        Raises
        ------
        AudioDeviceError
            If the microphone cannot be opened within 1 second.
        """
        try:
            import sounddevice as _sd
        except ImportError as exc:
            raise AudioDeviceError(
                "sounddevice is not installed — cannot capture audio"
            ) from exc

        device = self._config.audio_device if self._config.audio_device else None

        try:
            self._stream = _sd.InputStream(
                samplerate=self._config.sample_rate,
                channels=1,
                dtype="float32",
                device=device,
                callback=self._audio_callback,
                blocksize=int(self._config.sample_rate * 0.1),  # 100 ms blocks
            )
            self._stream.start()
        except Exception as exc:
            raise AudioDeviceError(
                f"Failed to open audio device: {exc}"
            ) from exc

        self._active = True
        self._start_time = time.monotonic()
        self._silence_duration_s = 0.0
        self._stop_event.clear()

        # Launch the daemon thread that monitors silence and emits events.
        self._monitor_thread = threading.Thread(
            target=self._silence_monitor,
            daemon=True,
        )
        self._monitor_thread.start()

    def stop(self) -> None:
        """Manually stop audio capture."""
        if not self._active:
            return

        self._active = False
        self._stop_event.set()

        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=2.0)
            self._monitor_thread = None

    def get_full_audio(self) -> np.ndarray:
        """Return the complete recorded audio as a 1-D float32 numpy array.

        The array is 16 kHz, mono, float32 (values in [-1.0, 1.0]).
        Returns an empty array if nothing has been recorded.
        """
        with self._lock:
            if not self._chunks:
                return np.array([], dtype=np.float32)
            return np.concatenate(self._chunks)

    def save_wav(self, path: str) -> None:
        """Save the full recording as a 16-bit PCM WAV file at *path*."""
        audio = self.get_full_audio()
        if audio.size == 0:
            # Write a valid but empty WAV.
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)  # 16-bit
                wf.setframerate(self._config.sample_rate)
            return

        # Convert float32 [-1.0, 1.0] → int16.
        int16_audio = np.clip(audio * 32767, -32768, 32767).astype(np.int16)

        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(self._config.sample_rate)
            wf.writeframes(int16_audio.tobytes())

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_active(self) -> bool:
        """Whether the capture session is currently active."""
        return self._active

    @property
    def current_silence_duration_s(self) -> float:
        """Current accumulated continuous silence duration in seconds."""
        return self._silence_duration_s

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: object,
    ) -> None:
        """Called by sounddevice for each audio block.

        Appends the chunk to the buffer and updates silence tracking.
        """
        # indata shape: (frames, 1) — squeeze to 1-D.
        chunk = indata[:, 0].copy()

        with self._lock:
            self._chunks.append(chunk)

        # Compute RMS of the chunk for silence detection.
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        chunk_duration_s = len(chunk) / self._config.sample_rate

        if rms < self._noise_floor_rms:
            self._silence_duration_s += chunk_duration_s
        else:
            self._silence_duration_s = 0.0

    def _silence_monitor(self) -> None:
        """Background thread that periodically checks silence and emits events."""
        while not self._stop_event.is_set():
            self._stop_event.wait(timeout=_SILENCE_MONITOR_INTERVAL_S)

            if not self._active:
                break

            current_silence = self._silence_duration_s
            threshold = self._config.silence_threshold_s

            if current_silence > 0:
                # Emit progress event so listeners can track silence build-up.
                self._event_bus.emit(
                    SilenceProgressEvent(
                        current_silence_s=current_silence,
                        threshold_s=threshold,
                    )
                )

            if current_silence >= threshold:
                total_duration = (
                    time.monotonic() - self._start_time
                    if self._start_time is not None
                    else 0.0
                )
                self._event_bus.emit(
                    SessionTerminatedEvent(
                        reason="silence_threshold",
                        total_duration_s=total_duration,
                    )
                )
                self.stop()
                break
