"""Focused tests for the PAUSE/RESUME master interaction state added to
run_probe.py's run() loop.

run() itself needs a real webcam/MediaPipe session and can't be unit
tested directly. These tests exercise the exact same building blocks
run() uses -- LiveSignalProcessor, ClickController, ScrollController,
VolumeController -- and reproduce run()'s own FIST-edge toggle logic
verbatim (mirrored below, not imported, since it lives inline in run()'s
loop body) so the tested behavior matches what actually executes.

Scope (per implementation instructions):
- starts ACTIVE
- FIST toggles ACTIVE -> PAUSED
- held FIST toggles only once
- FIST release re-arms the toggle
- next FIST toggles PAUSED -> ACTIVE
- actions are blocked while PAUSED
- FIST still works while PAUSED
- armed click is invalidated when entering PAUSED
- OPEN -> FIST -> PINCH cannot click
- normal ACTIVE click behavior still works
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT))

from run_probe import LiveSignalProcessor, CONFIRMATION_FRAMES, MIN_HAND_SIZE_PX

REPO_ROOT = PROJ_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.controls.click_controller import ClickController, ClickConfig
from src.controls.scroll_controller import ScrollController, ScrollConfig
from src.controls.volume_controller import VolumeController, VolumeConfig


class L:
    """Minimal landmark stand-in with the .x/.y/.z attributes measurements.py reads."""

    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = x
        self.y = y
        self.z = z


FRAME_W, FRAME_H = 640, 480


def _landmarks(fingers_extended: dict[str, bool]) -> list[L]:
    """Build a synthetic 21-point hand landmark list (same fixture shape as
    test_fist_detection.py, kept local so this file has no cross-file
    dependency on that test module)."""
    lm = [L(0.0, 0.0) for _ in range(21)]

    lm[0] = L(0.50, 0.50)  # WRIST
    lm[5] = L(0.50, 0.35)  # INDEX_MCP

    def place(tip_idx: int, pip_idx: int, base_y: float, extended: bool):
        pip_y = base_y - 0.03
        tip_y = base_y - (0.10 if extended else 0.01)
        lm[pip_idx] = L(0.50, pip_y)
        lm[tip_idx] = L(0.50, tip_y)

    place(8, 6, 0.30, fingers_extended.get("index", True))
    place(12, 10, 0.28, fingers_extended.get("middle", True))
    place(16, 14, 0.26, fingers_extended.get("ring", True))
    place(20, 18, 0.24, fingers_extended.get("pinky", True))

    lm[3] = L(0.40, 0.48)
    lm[4] = L(0.30, 0.46)

    return lm


def _measurements(fingers_extended: dict[str, bool]):
    from measurements import compute_measurements

    landmarks = _landmarks(fingers_extended)
    m = compute_measurements(landmarks, FRAME_W, FRAME_H)
    assert m.hand_size_px is not None and m.hand_size_px >= MIN_HAND_SIZE_PX
    return m


def _pinch_measurements():
    from measurements import compute_measurements

    landmarks = _landmarks(
        {"index": True, "middle": True, "ring": True, "pinky": True}
    )
    index_tip = landmarks[8]
    landmarks[4] = L(index_tip.x + 0.01, index_tip.y + 0.01)
    return compute_measurements(landmarks, FRAME_W, FRAME_H)


# Feeding pinch measurements after an EMA state that started near a
# high (OPEN) ratio needs more frames than CONFIRMATION_FRAMES alone:
# the smoothed ratio must first fall below PINCH_THRESHOLD (several
# frames of EMA decay), and only then does the CONFIRMATION_FRAMES
# consecutive-candidate debounce start counting. This is a test-fixture
# concern, not implementation behavior -- verified numerically before
# picking this margin.
PINCH_SETTLE_FRAMES = 40

OPEN_HAND = {"index": True, "middle": True, "ring": True, "pinky": True}
FIST_HAND = {"index": False, "middle": False, "ring": False, "pinky": False}
VOLUME_HAND = {"index": False, "middle": False, "ring": True, "pinky": True}


class PauseHarness:
    """Reproduces run()'s FIST-edge PAUSE/RESUME toggle and the four
    per-action gates, verbatim to the logic added in run_probe.py, wired to
    real controller instances (all dry-run -- no OS/pyautogui/pycaw calls).

    This is deliberately a small harness, not a new abstraction the
    application carries -- run_probe.py's own loop has no equivalent
    reusable object; this class exists only so the same decision sequence
    can be driven frame-by-frame in a test without a webcam.
    """

    def __init__(self) -> None:
        self.processor = LiveSignalProcessor()
        self.click = ClickController(ClickConfig(enabled=True, dry_run=True))
        self.scroll = ScrollController(ScrollConfig(confirmation_frames=1, frame_interval=1))
        self.volume = VolumeController(VolumeConfig(enabled=True, dry_run=True))

        self.interaction_state = "ACTIVE"
        self.fist_confirmed_prev = False

        self.last_click_result = None
        self.last_scroll_result = None
        self.last_volume_result = None

    def frame(self, measurements, two_finger_active: bool = False, ry: float | None = None):
        (_, _, _, _, confirmed) = self.processor.process_frame(
            True, measurements
        )
        ring_pinky_ratio = self.processor.smoothed_ring_pinky_ratio

        fist_confirmed_now = confirmed == "FIST"
        if fist_confirmed_now and not self.fist_confirmed_prev:
            self.interaction_state = (
                "PAUSED" if self.interaction_state == "ACTIVE" else "ACTIVE"
            )
            if self.interaction_state == "PAUSED":
                self.click.process_gesture("NO HAND")
        self.fist_confirmed_prev = fist_confirmed_now

        actions_allowed = self.interaction_state == "ACTIVE"

        if actions_allowed:
            self.last_scroll_result = self.scroll.process(
                two_finger_active=two_finger_active, ry=ry, tracking_lost=False
            )
        else:
            self.last_scroll_result = self.scroll.process(
                two_finger_active=False, ry=None, tracking_lost=True
            )

        if actions_allowed:
            self.last_click_result = self.click.process_gesture(confirmed)
        else:
            self.last_click_result = None

        # Volume posture is derived from measurements.finger_extended, the
        # same way run_probe.py derives volume_active_posture -- ring+pinky
        # extended, index+middle NOT extended. The ratio itself now comes
        # from the ring-pinky EMA on the processor, not the thumb-index one.
        volume_active_posture = (
            not measurements.finger_extended.get("index", False)
            and not measurements.finger_extended.get("middle", False)
            and measurements.finger_extended.get("ring", False)
            and measurements.finger_extended.get("pinky", False)
        )

        self.last_volume_result = self.volume.process(
            ratio=ring_pinky_ratio,
            active=volume_active_posture and actions_allowed,
        )

        return confirmed

    def feed(self, measurements, n: int, **kwargs):
        confirmed = None
        for _ in range(n):
            confirmed = self.frame(measurements, **kwargs)
        return confirmed


def test_starts_active():
    h = PauseHarness()
    assert h.interaction_state == "ACTIVE"


def test_fist_toggles_active_to_paused():
    h = PauseHarness()
    m = _measurements(FIST_HAND)

    confirmed = h.feed(m, CONFIRMATION_FRAMES)
    assert confirmed == "FIST"
    assert h.interaction_state == "PAUSED"


def test_held_fist_toggles_only_once():
    h = PauseHarness()
    m = _measurements(FIST_HAND)

    h.feed(m, CONFIRMATION_FRAMES)
    assert h.interaction_state == "PAUSED"

    # Continue holding the same confirmed FIST for many more frames.
    for _ in range(20):
        h.frame(m)
    assert h.interaction_state == "PAUSED", "holding FIST must not toggle again"


def test_fist_release_rearms_and_next_fist_toggles_back_to_active():
    h = PauseHarness()
    fist_m = _measurements(FIST_HAND)
    open_m = _measurements(OPEN_HAND)

    h.feed(fist_m, CONFIRMATION_FRAMES)
    assert h.interaction_state == "PAUSED"

    # Release: confirmed becomes OPEN (non-FIST) -- this must re-arm the
    # edge without itself toggling anything (still PAUSED).
    confirmed = h.feed(open_m, CONFIRMATION_FRAMES)
    assert confirmed == "OPEN"
    assert h.interaction_state == "PAUSED", "releasing FIST must not itself toggle"

    # A fresh confirmed FIST now toggles PAUSED -> ACTIVE.
    confirmed = h.feed(fist_m, CONFIRMATION_FRAMES)
    assert confirmed == "FIST"
    assert h.interaction_state == "ACTIVE"


def test_fist_detection_continues_while_paused():
    """The classifier must keep confirming FIST while paused -- otherwise
    resume would be impossible."""
    h = PauseHarness()
    m = _measurements(FIST_HAND)

    h.feed(m, CONFIRMATION_FRAMES)
    assert h.interaction_state == "PAUSED"

    # Even while paused, the classifier keeps reporting confirmed FIST for
    # as long as the pose is held (this is what test_held_fist_toggles_only_once
    # also relies on) -- check it directly here.
    confirmed = h.frame(m)
    assert confirmed == "FIST"


def test_paused_blocks_scroll():
    h = PauseHarness()
    fist_m = _measurements(FIST_HAND)
    h.feed(fist_m, CONFIRMATION_FRAMES)
    assert h.interaction_state == "PAUSED"

    # Feed a strong, sustained UP-scroll orientation while paused.
    for _ in range(5):
        h.frame(fist_m, two_finger_active=True, ry=-0.8)

    assert h.last_scroll_result.scroll_amount == 0
    assert h.last_scroll_result.executed is False


def test_paused_blocks_volume():
    h = PauseHarness()
    fist_m = _measurements(FIST_HAND)
    volume_m = _measurements(VOLUME_HAND)

    h.feed(fist_m, CONFIRMATION_FRAMES)
    assert h.interaction_state == "PAUSED"

    # Feed a genuine ring+pinky (volume) posture while still paused -- this
    # isolates Pause itself as the blocker, not merely a posture mismatch.
    h.frame(volume_m)
    assert h.last_volume_result.active is False
    assert h.last_volume_result.executed is False


def test_paused_blocks_click_result_is_not_even_processed():
    h = PauseHarness()
    fist_m = _measurements(FIST_HAND)
    h.feed(fist_m, CONFIRMATION_FRAMES)
    assert h.interaction_state == "PAUSED"
    # Mirrors run_probe.py exactly: click_controller.process_gesture is not
    # called at all while paused.
    assert h.last_click_result is None


def test_armed_click_is_invalidated_entering_paused():
    h = PauseHarness()
    open_m = _measurements(OPEN_HAND)
    fist_m = _measurements(FIST_HAND)

    h.feed(open_m, CONFIRMATION_FRAMES)
    assert h.click.armed is True, "sanity check: OPEN should arm"

    h.feed(fist_m, CONFIRMATION_FRAMES)
    assert h.interaction_state == "PAUSED"
    assert h.click.armed is False, "entering PAUSED must deterministically disarm"


def test_open_fist_pinch_cannot_click():
    h = PauseHarness()
    open_m = _measurements(OPEN_HAND)
    fist_m = _measurements(FIST_HAND)
    pinch_m = _pinch_measurements()

    # OPEN arms.
    h.feed(open_m, CONFIRMATION_FRAMES)
    assert h.click.armed is True

    # FIST toggles to PAUSED and disarms.
    h.feed(fist_m, CONFIRMATION_FRAMES)
    assert h.interaction_state == "PAUSED"
    assert h.click.armed is False

    # While still paused, the hand relaxes into a pinch shape. Classifier
    # will eventually confirm PINCH, but click must never be fed it.
    confirmed = h.feed(pinch_m, PINCH_SETTLE_FRAMES)
    assert confirmed == "PINCH"
    assert h.last_click_result is None  # click was never called this frame
    assert h.click.armed is False  # frozen, unaffected by the paused PINCH

    # Resume: a fresh FIST toggles back to ACTIVE.
    confirmed = h.feed(fist_m, CONFIRMATION_FRAMES)
    assert confirmed == "FIST"
    assert h.interaction_state == "ACTIVE"

    # Immediately after resume, the hand is still in the pinch shape.
    # Because armed was disarmed on pause-entry and never re-armed by a
    # fresh OPEN since, this PINCH must NOT click.
    confirmed = h.feed(pinch_m, PINCH_SETTLE_FRAMES)
    assert confirmed == "PINCH"
    assert h.last_click_result.click_triggered is False, (
        "OPEN -> FIST -> PINCH must never click, even immediately after resume"
    )


def test_normal_active_click_behavior_still_works():
    """Regression: a plain OPEN -> PINCH click (no pause involved at all)
    still fires exactly once, unaffected by the Pause addition."""
    h = PauseHarness()
    open_m = _measurements(OPEN_HAND)
    pinch_m = _pinch_measurements()

    h.feed(open_m, CONFIRMATION_FRAMES)
    assert h.click.armed is True

    click_fired_count = 0
    confirmed = None
    for _ in range(PINCH_SETTLE_FRAMES):
        confirmed = h.frame(pinch_m)
        if h.last_click_result is not None and h.last_click_result.click_triggered:
            click_fired_count += 1

    assert confirmed == "PINCH"
    assert click_fired_count == 1, "PINCH should fire exactly once, on first confirmation"


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
