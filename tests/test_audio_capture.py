"""Tests for the AudioCaptureModule in audio_capture.py.

Since sounddevice requires a real audio device, we mock the InputStream
and test the module's logic: silence tracking, event emission, WAV saving,
buffer management, and device selection.
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
import wave
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from TranscriptGenerator.audio_capture import (
    AudioCaptureModule,
    AudioDeviceError,
    _DEFAULT_NOISE_FLOOR_RMS,
)
from TranscriptGenerator.config import SessionConfig
from TranscriptGenerator.events import (
    EventBus,
    SessionTerminatedEvent,
    SilenceProgressEvent,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_silent_chunk(frames: int = 1600) -> np.ndarray:
    """Return a silent audio chunk (all zeros), shape (frames, 1)."""
    return np.zeros((frames, 1), dtype=np.float32)


def _make_loud_chunk(frames: int = 1600, amplitude: float = 0.5) -> np.ndarray:
    """Return a loud audio chunk (sine wave), shape (frames, 1)."""
    t = np.linspace(0, 1, frames, dtype=np.float32)
    signal = (amplitude * np.sin(2 * np.pi * 440 * t)).reshape(-1, 1)
    return signal


# ---------------------------------------------------------------------------
# AudioDeviceError tests
# ---------------------------------------------------------------------------


class TestAudioDeviceError:
    def test_is_exception(self):
        assert issubclass(AudioDeviceError, Exception)

    def test_message(self):
        err = AudioDeviceError("mic not found")
        assert str(err) == "mic not found"


# ---------------------------------------------------------------------------
# AudioCaptureModule — construction
# ---------------------------------------------------------------------------


class TestAudioCaptureModuleInit:
    def test_initial_state(self):
        config = SessionConfig()
        bus = EventBus()
        module = AudioCaptureModule(config, bus)

        assert module.is_active is False
        assert module.current_silence_duration_s == 0.0

    def test_get_full_audio_empty_before_start(self):
        config = SessionConfig()
        bus = EventBus()
        module = AudioCaptureModule(config, bus)

        audio = module.get_full_audio()
        assert isinstance(audio, np.ndarray)
        assert audio.dtype == np.float32
        assert audio.size == 0


# ---------------------------------------------------------------------------
# AudioCaptureModule — audio callback logic
# ---------------------------------------------------------------------------


class TestAudioCallback:
    def test_callback_appends_chunks(self):
        config = SessionConfig(sample_rate=16000)
        bus = EventBus()
        module = AudioCaptureModule(config, bus)

        # Simulate two audio callbacks.
        chunk1 = _make_loud_chunk(1600)
        chunk2 = _make_loud_chunk(800)
        module._audio_callback(chunk1, 1600, None, None)
        module._audio_callback(chunk2, 800, None, None)

        audio = module.get_full_audio()
        assert audio.shape == (2400,)
        assert audio.dtype == np.float32

    def test_callback_tracks_silence(self):
        config = SessionConfig(sample_rate=16000)
        bus = EventBus()
        module = AudioCaptureModule(config, bus)

        # Feed silent chunks — each is 1600 frames = 0.1s at 16kHz.
        for _ in range(10):
            module._audio_callback(_make_silent_chunk(1600), 1600, None, None)

        # 10 chunks × 0.1s = 1.0s of silence.
        assert module.current_silence_duration_s == pytest.approx(1.0, abs=0.01)

    def test_callback_resets_silence_on_loud_audio(self):
        config = SessionConfig(sample_rate=16000)
        bus = EventBus()
        module = AudioCaptureModule(config, bus)

        # Accumulate some silence.
        for _ in range(5):
            module._audio_callback(_make_silent_chunk(1600), 1600, None, None)
        assert module.current_silence_duration_s > 0

        # Loud chunk resets silence counter.
        module._audio_callback(_make_loud_chunk(1600), 1600, None, None)
        assert module.current_silence_duration_s == 0.0

    def test_callback_silence_accumulates_correctly(self):
        config = SessionConfig(sample_rate=16000)
        bus = EventBus()
        module = AudioCaptureModule(config, bus)

        # 3200 frames at 16kHz = 0.2s per chunk.
        for _ in range(5):
            module._audio_callback(_make_silent_chunk(3200), 3200, None, None)

        assert module.current_silence_duration_s == pytest.approx(1.0, abs=0.01)


# ---------------------------------------------------------------------------
# AudioCaptureModule — get_full_audio / save_wav
# ---------------------------------------------------------------------------


class TestGetFullAudio:
    def test_concatenates_all_chunks(self):
        config = SessionConfig(sample_rate=16000)
        bus = EventBus()
        module = AudioCaptureModule(config, bus)

        for i in range(5):
            chunk = np.full((100, 1), fill_value=float(i) * 0.1, dtype=np.float32)
            module._audio_callback(chunk, 100, None, None)

        audio = module.get_full_audio()
        assert audio.shape == (500,)
        # First 100 samples should be 0.0, next 100 should be 0.1, etc.
        assert audio[0] == pytest.approx(0.0)
        assert audio[100] == pytest.approx(0.1)
        assert audio[400] == pytest.approx(0.4)


class TestSaveWav:
    def test_save_wav_creates_valid_file(self):
        config = SessionConfig(sample_rate=16000)
        bus = EventBus()
        module = AudioCaptureModule(config, bus)

        # Feed some audio.
        chunk = _make_loud_chunk(1600)
        module._audio_callback(chunk, 1600, None, None)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            path = f.name

        try:
            module.save_wav(path)

            with wave.open(path, "rb") as wf:
                assert wf.getnchannels() == 1
                assert wf.getsampwidth() == 2  # 16-bit
                assert wf.getframerate() == 16000
                assert wf.getnframes() == 1600
        finally:
            os.unlink(path)

    def test_save_wav_empty_recording(self):
        config = SessionConfig(sample_rate=16000)
        bus = EventBus()
        module = AudioCaptureModule(config, bus)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            path = f.name

        try:
            module.save_wav(path)

            with wave.open(path, "rb") as wf:
                assert wf.getnchannels() == 1
                assert wf.getsampwidth() == 2
                assert wf.getframerate() == 16000
                assert wf.getnframes() == 0
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# AudioCaptureModule — start / stop with mocked sounddevice
# ---------------------------------------------------------------------------


class TestStartStop:
    @patch("TranscriptGenerator.audio_capture.sd", create=True)
    def test_start_opens_stream(self, mock_sd_module):
        """start() should create and start an InputStream."""
        # We need to mock the import inside start().
        mock_stream = MagicMock()
        mock_sd = MagicMock()
        mock_sd.InputStream.return_value = mock_stream

        config = SessionConfig(sample_rate=16000)
        bus = EventBus()
        module = AudioCaptureModule(config, bus)

        with patch.dict("sys.modules", {"sounddevice": mock_sd}):
            module.start()

        assert module.is_active is True
        mock_sd.InputStream.assert_called_once()
        mock_stream.start.assert_called_once()

        # Clean up.
        module._active = False
        module._stop_event.set()

    @patch("TranscriptGenerator.audio_capture.sd", create=True)
    def test_stop_closes_stream(self, mock_sd_module):
        mock_stream = MagicMock()
        mock_sd = MagicMock()
        mock_sd.InputStream.return_value = mock_stream

        config = SessionConfig(sample_rate=16000)
        bus = EventBus()
        module = AudioCaptureModule(config, bus)

        with patch.dict("sys.modules", {"sounddevice": mock_sd}):
            module.start()
            module.stop()

        assert module.is_active is False
        mock_stream.stop.assert_called_once()
        mock_stream.close.assert_called_once()

    def test_start_raises_audio_device_error_when_sounddevice_missing(self):
        config = SessionConfig()
        bus = EventBus()
        module = AudioCaptureModule(config, bus)

        with patch.dict("sys.modules", {"sounddevice": None}):
            with pytest.raises(AudioDeviceError, match="sounddevice"):
                module.start()

    @patch("TranscriptGenerator.audio_capture.sd", create=True)
    def test_start_raises_audio_device_error_on_stream_failure(self, mock_sd_module):
        mock_sd = MagicMock()
        mock_sd.InputStream.side_effect = RuntimeError("No device")

        config = SessionConfig()
        bus = EventBus()
        module = AudioCaptureModule(config, bus)

        with patch.dict("sys.modules", {"sounddevice": mock_sd}):
            with pytest.raises(AudioDeviceError, match="Failed to open audio device"):
                module.start()

    @patch("TranscriptGenerator.audio_capture.sd", create=True)
    def test_start_uses_custom_audio_device(self, mock_sd_module):
        mock_stream = MagicMock()
        mock_sd = MagicMock()
        mock_sd.InputStream.return_value = mock_stream

        config = SessionConfig(audio_device="USB Microphone")
        bus = EventBus()
        module = AudioCaptureModule(config, bus)

        with patch.dict("sys.modules", {"sounddevice": mock_sd}):
            module.start()

        call_kwargs = mock_sd.InputStream.call_args
        assert call_kwargs[1]["device"] == "USB Microphone" or call_kwargs.kwargs.get("device") == "USB Microphone"

        module._active = False
        module._stop_event.set()

    def test_stop_is_idempotent(self):
        config = SessionConfig()
        bus = EventBus()
        module = AudioCaptureModule(config, bus)

        # Calling stop when not active should not raise.
        module.stop()
        module.stop()


# ---------------------------------------------------------------------------
# AudioCaptureModule — silence monitor and event emission
# ---------------------------------------------------------------------------


class TestSilenceMonitor:
    def test_emits_silence_progress_event(self):
        config = SessionConfig(silence_threshold_s=5.0, sample_rate=16000)
        bus = EventBus()
        events_received: list[SilenceProgressEvent] = []
        bus.subscribe(SilenceProgressEvent, events_received.append)

        module = AudioCaptureModule(config, bus)
        module._active = True
        module._start_time = time.monotonic()
        module._stop_event.clear()

        # Simulate silence accumulation.
        module._silence_duration_s = 2.0

        # Run the monitor in a thread briefly.
        monitor = threading.Thread(target=module._silence_monitor, daemon=True)
        monitor.start()

        # Wait for at least one emission cycle.
        time.sleep(0.8)
        module._active = False
        module._stop_event.set()
        monitor.join(timeout=2.0)

        assert len(events_received) >= 1
        assert events_received[0].current_silence_s == 2.0
        assert events_received[0].threshold_s == 5.0

    def test_emits_session_terminated_on_threshold(self):
        config = SessionConfig(silence_threshold_s=2.0, sample_rate=16000)
        bus = EventBus()
        terminated_events: list[SessionTerminatedEvent] = []
        bus.subscribe(SessionTerminatedEvent, terminated_events.append)

        module = AudioCaptureModule(config, bus)
        module._active = True
        module._start_time = time.monotonic()
        module._stop_event.clear()

        # Set silence above threshold.
        module._silence_duration_s = 3.0

        monitor = threading.Thread(target=module._silence_monitor, daemon=True)
        monitor.start()

        # Wait for the monitor to detect and terminate.
        time.sleep(1.0)
        monitor.join(timeout=2.0)

        assert len(terminated_events) == 1
        assert terminated_events[0].reason == "silence_threshold"
        assert terminated_events[0].total_duration_s > 0
        assert module.is_active is False

    def test_no_events_when_no_silence(self):
        config = SessionConfig(silence_threshold_s=5.0, sample_rate=16000)
        bus = EventBus()
        events_received: list = []
        bus.subscribe(SilenceProgressEvent, events_received.append)
        bus.subscribe(SessionTerminatedEvent, events_received.append)

        module = AudioCaptureModule(config, bus)
        module._active = True
        module._start_time = time.monotonic()
        module._stop_event.clear()

        # Silence is 0 — no events should be emitted.
        module._silence_duration_s = 0.0

        monitor = threading.Thread(target=module._silence_monitor, daemon=True)
        monitor.start()

        time.sleep(0.8)
        module._active = False
        module._stop_event.set()
        monitor.join(timeout=2.0)

        # No silence progress events should have been emitted.
        assert len(events_received) == 0
