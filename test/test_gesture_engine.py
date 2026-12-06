"""Unit tests for the dependency-light gesture signal engine."""

from types import SimpleNamespace

from src.gestures.gesture_engine import (
    CONFIRMATION_FRAMES,
    EMA_ALPHA,
    UNKNOWN_GRACE_FRAMES,
    LiveSignalProcessor,
)


def measurements(
    pinch=0.8,
    ring_pinky=0.4,
    hand_size=100.0,
    fingers=None,
):
    return SimpleNamespace(
        hand_size_px=hand_size,
        hand_relative_pinch_ratio=pinch,
        hand_relative_ring_pinky_ratio=ring_pinky,
        finger_extended=fingers or {
            "index": True, "middle": True, "ring": True, "pinky": True
        },
    )


def feed(processor, m, frames):
    result = None
    for _ in range(frames):
        result = processor.process_frame(True, m)
    return result


def test_open_requires_temporal_confirmation():
    processor = LiveSignalProcessor()
    result = feed(processor, measurements(), CONFIRMATION_FRAMES - 1)
    assert result[3] == "OPEN"
    assert result[4] == "NO HAND"

    result = processor.process_frame(True, measurements())
    assert result[4] == "OPEN"


def test_fist_precedes_low_pinch_ratio_classification():
    processor = LiveSignalProcessor()
    fist = measurements(
        pinch=0.1,
        fingers={"index": False, "middle": False, "ring": False, "pinky": False},
    )
    result = feed(processor, fist, CONFIRMATION_FRAMES)
    assert result[3] == "FIST"
    assert result[4] == "FIST"
    assert processor.smoothed_ratio is None


def test_pinch_uses_ema_and_temporal_confirmation():
    processor = LiveSignalProcessor()
    open_measurement = measurements(pinch=0.9)
    feed(processor, open_measurement, CONFIRMATION_FRAMES)
    previous = processor.smoothed_ratio

    pinch_measurement = measurements(
        pinch=0.1,
        fingers={"index": True, "middle": False, "ring": False, "pinky": False},
    )
    processor.process_frame(True, pinch_measurement)
    expected = EMA_ALPHA * 0.1 + (1.0 - EMA_ALPHA) * previous
    assert processor.smoothed_ratio == expected


def test_ring_pinky_ratio_is_smoothed_independently():
    processor = LiveSignalProcessor()
    first = measurements(ring_pinky=0.2)
    processor.process_frame(True, first)
    assert processor.smoothed_ring_pinky_ratio == 0.2

    second = measurements(ring_pinky=0.8)
    processor.process_frame(True, second)
    expected = EMA_ALPHA * 0.8 + (1.0 - EMA_ALPHA) * 0.2
    assert processor.smoothed_ring_pinky_ratio == expected


def test_unknown_candidate_preserves_open_only_for_grace_window():
    processor = LiveSignalProcessor()
    feed(processor, measurements(), CONFIRMATION_FRAMES)
    too_small = measurements(hand_size=10.0)

    for _ in range(UNKNOWN_GRACE_FRAMES):
        result = processor.process_frame(True, too_small)
        assert result[3] == "UNKNOWN"
        assert result[4] == "OPEN"

    result = processor.process_frame(True, too_small)
    assert result[4] == "UNKNOWN"


def test_tracking_loss_resets_after_grace_window():
    processor = LiveSignalProcessor()
    feed(processor, measurements(), CONFIRMATION_FRAMES)

    for _ in range(UNKNOWN_GRACE_FRAMES):
        result = processor.process_frame(False, None)
        assert result[4] == "OPEN"

    result = processor.process_frame(False, None)
    assert result[3] == "NO HAND"
    assert result[4] == "NO HAND"
    assert processor.smoothed_ratio is None
    assert processor.tracking_loss_counter == 0


def test_reset_clears_all_temporal_state():
    processor = LiveSignalProcessor()
    feed(processor, measurements(), CONFIRMATION_FRAMES)
    processor.reset()

    assert processor.smoothed_ratio is None
    assert processor.smoothed_ring_pinky_ratio is None
    assert processor.candidate_gesture == "NO HAND"
    assert processor.confirmed_gesture == "NO HAND"
    assert processor.pending_candidate is None
    assert processor.candidate_frame_count == 0
    assert processor.grace_counter == 0
    assert processor.tracking_loss_counter == 0
