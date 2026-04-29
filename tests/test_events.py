"""Tests for the EventBus and event dataclasses in events.py."""

from TranscriptGenerator.events import (
    EventBus,
    LineTranscribedEvent,
    SessionTerminatedEvent,
    SilenceProgressEvent,
    SpeakerDetectedEvent,
)


# ---------------------------------------------------------------------------
# Event dataclass tests
# ---------------------------------------------------------------------------


class TestLineTranscribedEvent:
    def test_fields(self):
        evt = LineTranscribedEvent(text="hello world", speaker_label="SPEAKER_00", timestamp_s=1.5)
        assert evt.text == "hello world"
        assert evt.speaker_label == "SPEAKER_00"
        assert evt.timestamp_s == 1.5


class TestSpeakerDetectedEvent:
    def test_fields(self):
        evt = SpeakerDetectedEvent(speaker_count=2, new_speaker_label="SPEAKER_01")
        assert evt.speaker_count == 2
        assert evt.new_speaker_label == "SPEAKER_01"


class TestSilenceProgressEvent:
    def test_fields(self):
        evt = SilenceProgressEvent(current_silence_s=3.2, threshold_s=5.0)
        assert evt.current_silence_s == 3.2
        assert evt.threshold_s == 5.0


class TestSessionTerminatedEvent:
    def test_fields(self):
        evt = SessionTerminatedEvent(reason="silence_threshold", total_duration_s=120.5)
        assert evt.reason == "silence_threshold"
        assert evt.total_duration_s == 120.5


# ---------------------------------------------------------------------------
# EventBus tests
# ---------------------------------------------------------------------------


class TestEventBus:
    def test_subscribe_and_emit(self):
        bus = EventBus()
        received = []
        bus.subscribe(LineTranscribedEvent, received.append)

        evt = LineTranscribedEvent(text="hi", speaker_label="SPEAKER_00", timestamp_s=0.0)
        bus.emit(evt)

        assert received == [evt]

    def test_emit_without_subscribers_does_nothing(self):
        bus = EventBus()
        # Should not raise
        bus.emit(LineTranscribedEvent(text="hi", speaker_label="SPEAKER_00", timestamp_s=0.0))

    def test_multiple_subscribers_same_event(self):
        bus = EventBus()
        log_a: list = []
        log_b: list = []
        bus.subscribe(SpeakerDetectedEvent, log_a.append)
        bus.subscribe(SpeakerDetectedEvent, log_b.append)

        evt = SpeakerDetectedEvent(speaker_count=1, new_speaker_label="SPEAKER_00")
        bus.emit(evt)

        assert log_a == [evt]
        assert log_b == [evt]

    def test_subscribers_called_in_registration_order(self):
        bus = EventBus()
        order: list[int] = []
        bus.subscribe(SilenceProgressEvent, lambda _: order.append(1))
        bus.subscribe(SilenceProgressEvent, lambda _: order.append(2))
        bus.subscribe(SilenceProgressEvent, lambda _: order.append(3))

        bus.emit(SilenceProgressEvent(current_silence_s=1.0, threshold_s=5.0))

        assert order == [1, 2, 3]

    def test_different_event_types_isolated(self):
        bus = EventBus()
        line_events: list = []
        speaker_events: list = []
        bus.subscribe(LineTranscribedEvent, line_events.append)
        bus.subscribe(SpeakerDetectedEvent, speaker_events.append)

        line_evt = LineTranscribedEvent(text="a", speaker_label="SPEAKER_00", timestamp_s=0.0)
        speaker_evt = SpeakerDetectedEvent(speaker_count=2, new_speaker_label="SPEAKER_01")

        bus.emit(line_evt)
        bus.emit(speaker_evt)

        assert line_events == [line_evt]
        assert speaker_events == [speaker_evt]

    def test_emit_session_terminated(self):
        bus = EventBus()
        received = []
        bus.subscribe(SessionTerminatedEvent, received.append)

        evt = SessionTerminatedEvent(reason="manual_stop", total_duration_s=60.0)
        bus.emit(evt)

        assert len(received) == 1
        assert received[0].reason == "manual_stop"
        assert received[0].total_duration_s == 60.0

    def test_multiple_emits(self):
        bus = EventBus()
        received = []
        bus.subscribe(LineTranscribedEvent, received.append)

        for i in range(5):
            bus.emit(LineTranscribedEvent(text=f"line {i}", speaker_label="SPEAKER_00", timestamp_s=float(i)))

        assert len(received) == 5
        assert [e.text for e in received] == [f"line {i}" for i in range(5)]
