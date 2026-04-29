"""Event system for real-time progress feedback.

Defines the EventBus (subscribe/emit pattern) and event dataclasses
for line transcription, speaker detection, silence progress, and
session termination notifications.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable


# ---------------------------------------------------------------------------
# Event dataclasses
# ---------------------------------------------------------------------------


@dataclass
class LineTranscribedEvent:
    """Emitted when a line segment is finalised during transcription."""

    text: str
    speaker_label: str
    timestamp_s: float


@dataclass
class SpeakerDetectedEvent:
    """Emitted when a new speaker is detected."""

    speaker_count: int
    new_speaker_label: str


@dataclass
class SilenceProgressEvent:
    """Emitted periodically while silence is accumulating."""

    current_silence_s: float
    threshold_s: float


@dataclass
class SessionTerminatedEvent:
    """Emitted when the recording session ends."""

    reason: str  # "silence_threshold" | "manual_stop"
    total_duration_s: float


# ---------------------------------------------------------------------------
# EventBus
# ---------------------------------------------------------------------------


class EventBus:
    """Simple publish/subscribe event bus.

    Subscribers register a callback for a specific event type.  When an
    event is emitted, all callbacks registered for that event's type are
    invoked in registration order.
    """

    def __init__(self) -> None:
        self._subscribers: dict[type, list[Callable]] = defaultdict(list)

    def subscribe(self, event_type: type, callback: Callable) -> None:
        """Register *callback* to be called whenever an event of *event_type* is emitted."""
        self._subscribers[event_type].append(callback)

    def emit(self, event: object) -> None:
        """Invoke all callbacks registered for the type of *event*."""
        for callback in self._subscribers.get(type(event), []):
            callback(event)
