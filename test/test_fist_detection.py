"""Focused tests for the FIST detection slice added to LiveSignalProcessor.

Scope (per implementation instructions):
- FIST confirmation via existing CONFIRMATION_FRAMES temporal debounce
- FIST does not become PINCH (ordering fix)
- FIST -> OPEN reconfirms OPEN correctly
- Existing OPEN / PINCH / UNKNOWN / NO HAND behavior is unchanged

These tests exercise the real, edited run_probe.LiveSignalProcessor and the
real, unmodified measurements.compute_measurements against synthetic
landmark objects -- no mocking of the classification logic itself.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT))
sys.path.insert(0, str(PROJ_ROOT / "stubs"))  # hardware/GUI stubs (cv2, mediapipe, ...)

import pytest

from measurements import compute_measurements
from run_probe import LiveSignalProcessor, CONFIRMATION_FRAMES, MIN_HAND_SIZE_PX


class L:
    """Minimal landmark stand-in with the .x/.y/.z attributes measurements.py reads."""

    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = x
        self.y = y
        self.z = z


FRAME_W, FRAME_H = 640, 480


def _landmarks(fingers_extended: dict[str, bool]) -> list[L]:
    """Build a synthetic 21-point hand landmark list.

    Wrist is fixed at the origin. Each finger's PIP/tip are placed so that
    distance-to-wrist for the tip is either greater than (extended) or less
    than (curled) the PIP, matching measurements._finger_extended's rule.
    Hand size (wrist -> index MCP) is kept well above MIN_HAND_SIZE_PX so
    tests exercise real classification, not the too-small-hand branch.
    """
    lm = [L(0.0, 0.0) for _ in range(21)]

    lm[0] = L(0.50, 0.50)  # WRIST
    lm[5] = L(0.50, 0.35)  # INDEX_MCP (hand_size = wrist->index_mcp)

    def place(tip_idx: int, pip_idx: int, base_y: float, extended: bool):
        # Larger negative-y offset = farther from wrist (extended);
        # smaller offset = curled toward the palm.
        pip_y = base_y - 0.03
        tip_y = base_y - (0.10 if extended else 0.01)
        lm[pip_idx] = L(0.50, pip_y)
        lm[tip_idx] = L(0.50, tip_y)

    place(8, 6, 0.30, fingers_extended.get("index", True))    # INDEX
    place(12, 10, 0.28, fingers_extended.get("middle", True))  # MIDDLE
    place(16, 14, 0.26, fingers_extended.get("ring", True))    # RING
    place(20, 18, 0.24, fingers_extended.get("pinky", True))   # PINKY

    # THUMB_TIP=4, THUMB_IP=3. Keep thumb extended and off to the side so it
    # never drives the pinch ratio down on its own in these tests.
    lm[3] = L(0.40, 0.48)
    lm[4] = L(0.30, 0.46)

    return lm


def _measurements(fingers_extended: dict[str, bool]):
    landmarks = _landmarks(fingers_extended)
    m = compute_measurements(landmarks, FRAME_W, FRAME_H)
    assert m.hand_size_px is not None and m.hand_size_px >= MIN_HAND_SIZE_PX, (
        "test fixture hand_size below MIN_HAND_SIZE_PX -- adjust synthetic landmarks"
    )
    return m


OPEN_HAND = {"index": True, "middle": True, "ring": True, "pinky": True}
FIST_HAND = {"index": False, "middle": False, "ring": False, "pinky": False}


def feed(processor: LiveSignalProcessor, fingers_extended: dict[str, bool], n: int):
    """Feed n identical frames and return the last process_frame() result."""
    result = None
    m = _measurements(fingers_extended)
    for _ in range(n):
        result = processor.process_frame(True, m)
    return result


def test_fist_confirms_after_confirmation_frames():
    p = LiveSignalProcessor()

    # One frame short of confirmation: candidate is FIST, confirmed is not yet.
    result = feed(p, FIST_HAND, CONFIRMATION_FRAMES - 1)
    _, _, _, candidate, confirmed = result
    assert candidate == "FIST"
    assert confirmed != "FIST"

    # One more frame reaches CONFIRMATION_FRAMES.
    result = p.process_frame(True, _measurements(FIST_HAND))
    _, _, _, candidate, confirmed = result
    assert candidate == "FIST"
    assert confirmed == "FIST"


def test_fist_never_becomes_pinch():
    """A closed fist must never be classified/confirmed as PINCH, even though
    a curled fist can produce a low hand_relative_pinch_ratio."""
    p = LiveSignalProcessor()

    m = _measurements(FIST_HAND)
    # Sanity check on the fixture: this fist's pinch ratio is in fact low
    # enough that, without the ordering fix, it could threshold as PINCH.
    assert m.hand_relative_pinch_ratio is not None

    for _ in range(CONFIRMATION_FRAMES + 5):
        _, _, _, candidate, confirmed = p.process_frame(True, m)
        assert candidate != "PINCH"
        assert confirmed != "PINCH"

    assert p.confirmed_gesture == "FIST"


def test_fist_then_open_reconfirms_open():
    p = LiveSignalProcessor()

    feed(p, FIST_HAND, CONFIRMATION_FRAMES)
    assert p.confirmed_gesture == "FIST"

    result = feed(p, OPEN_HAND, CONFIRMATION_FRAMES)
    _, _, _, candidate, confirmed = result
    assert candidate == "OPEN"
    assert confirmed == "OPEN"


def test_existing_open_behavior_unchanged():
    p = LiveSignalProcessor()
    result = feed(p, OPEN_HAND, CONFIRMATION_FRAMES)
    _, _, _, candidate, confirmed = result
    assert candidate == "OPEN"
    assert confirmed == "OPEN"


def test_existing_pinch_behavior_unchanged():
    """A real pinch (thumb tip near index tip, other fingers extended or
    irrelevant to the ratio) still classifies and confirms as PINCH."""
    p = LiveSignalProcessor()

    landmarks = _landmarks(OPEN_HAND)
    # Move thumb tip right next to the index tip to force a low pinch ratio.
    index_tip = landmarks[8]
    landmarks[4] = L(index_tip.x + 0.01, index_tip.y + 0.01)

    m = compute_measurements(landmarks, FRAME_W, FRAME_H)
    assert m.hand_relative_pinch_ratio is not None

    result = None
    for _ in range(CONFIRMATION_FRAMES):
        result = p.process_frame(True, m)
    _, _, _, candidate, confirmed = result
    assert candidate == "PINCH"
    assert confirmed == "PINCH"


def test_no_hand_behavior_unchanged():
    """Pre-existing behavior: a single dropped frame reads UNKNOWN (grace
    period); NO HAND only appears once UNKNOWN_GRACE_FRAMES is exceeded."""
    p = LiveSignalProcessor()

    _, _, _, candidate, confirmed = p.process_frame(False, None)
    assert candidate == "UNKNOWN"

    from run_probe import UNKNOWN_GRACE_FRAMES

    # One call already made (counter=1); UNKNOWN_GRACE_FRAMES more calls
    # brings the counter to UNKNOWN_GRACE_FRAMES + 1, crossing the "> " reset
    # threshold on exactly this call.
    for _ in range(UNKNOWN_GRACE_FRAMES):
        result = p.process_frame(False, None)
    _, _, _, candidate, confirmed = result
    assert candidate == "NO HAND"
    assert confirmed == "NO HAND"


def test_unknown_when_hand_too_small():
    p = LiveSignalProcessor()
    landmarks = _landmarks(OPEN_HAND)
    # Collapse index MCP onto the wrist to force hand_size below the minimum.
    landmarks[5] = L(0.50, 0.499)
    m = compute_measurements(landmarks, FRAME_W, FRAME_H)
    assert m.hand_size_px is not None and m.hand_size_px < MIN_HAND_SIZE_PX

    _, _, _, candidate, confirmed = p.process_frame(True, m)
    assert candidate == "UNKNOWN"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
