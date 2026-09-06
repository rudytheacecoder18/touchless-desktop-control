"""Focused tests for the final gesture vocabulary correction:

    - INDEX only            -> cursor
    - THUMB + INDEX (PINCH) -> click (unchanged, not covered here)
    - INDEX + MIDDLE        -> scroll
    - RING + PINKY          -> volume (replaces the old thumb-index signal)
    - FIST                  -> pause/resume (unchanged, see test_pause_state.py)
    - OPEN PALM             -> neutral / no action

These mirror the exact posture-flag expressions added to run_probe.py's
run() loop (cursor_active / two_finger_active / volume_active_posture),
computed directly from measurements.finger_extended -- no camera needed.

Scope (per implementation instructions):
1. ring+pinky distance -> volume mapping
2. ring+pinky volume activates only in the volume posture
3. open palm does not scroll
4. open palm does not change volume
5. index+middle scroll does not change volume
6. ring+pinky volume does not scroll
7. index-only is cursor only
(items 8-11 -- pause blocking, and existing click/scroll/volume-safety
regressions -- are covered by test_pause_state.py and the pre-existing
test_click_controller.py / test_scroll_controller.py / test_volume_controller.py,
all re-run unchanged alongside this file.)
"""

from __future__ import annotations

import sys
from pathlib import Path

PROBE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROBE_DIR))

REPO_ROOT = PROBE_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from measurements import compute_measurements
from src.controls.volume_controller import VolumeController, VolumeConfig


class L:
    """Minimal landmark stand-in with the .x/.y/.z attributes measurements.py reads."""

    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = x
        self.y = y
        self.z = z


FRAME_W, FRAME_H = 640, 480


def _landmarks(fingers_extended: dict[str, bool]) -> list[L]:
    """Build a synthetic 21-point hand landmark list (same fixture shape used
    across the other test files, kept local so this file has no cross-file
    dependency). Wrist fixed at origin; each finger's PIP/tip placed so tip
    distance-to-wrist is greater (extended) or less (curled) than its PIP.
    """
    lm = [L(0.0, 0.0) for _ in range(21)]

    lm[0] = L(0.50, 0.50)  # WRIST
    lm[5] = L(0.50, 0.35)  # INDEX_MCP (hand_size reference)

    def place(tip_idx: int, pip_idx: int, base_y: float, extended: bool):
        pip_y = base_y - 0.03
        tip_y = base_y - (0.10 if extended else 0.01)
        lm[pip_idx] = L(0.50, pip_y)
        lm[tip_idx] = L(0.50, tip_y)

    place(8, 6, 0.30, fingers_extended.get("index", True))     # INDEX
    place(12, 10, 0.28, fingers_extended.get("middle", True))  # MIDDLE
    place(16, 14, 0.26, fingers_extended.get("ring", True))    # RING
    place(20, 18, 0.24, fingers_extended.get("pinky", True))   # PINKY

    # Thumb kept extended and off to the side -- not relevant to any posture
    # tested here, only to click, which this file does not test.
    lm[3] = L(0.40, 0.48)
    lm[4] = L(0.30, 0.46)

    return lm


def _measurements(fingers_extended: dict[str, bool]):
    landmarks = _landmarks(fingers_extended)
    return compute_measurements(landmarks, FRAME_W, FRAME_H)


# The five postures relevant to the final vocabulary.
CURSOR_HAND = {"index": True, "middle": False, "ring": False, "pinky": False}
SCROLL_HAND = {"index": True, "middle": True, "ring": False, "pinky": False}
VOLUME_HAND = {"index": False, "middle": False, "ring": True, "pinky": True}
FIST_HAND = {"index": False, "middle": False, "ring": False, "pinky": False}
OPEN_PALM_HAND = {"index": True, "middle": True, "ring": True, "pinky": True}


def postures(fingers_extended: dict[str, bool]) -> tuple[bool, bool, bool]:
    """Reproduces run_probe.py's exact cursor_active / two_finger_active /
    volume_active_posture expressions, given a finger_extended-style dict."""
    index_extended = fingers_extended.get("index", False)
    middle_extended = fingers_extended.get("middle", False)
    ring_extended = fingers_extended.get("ring", False)
    pinky_extended = fingers_extended.get("pinky", False)

    cursor_active = (
        index_extended and not middle_extended and not ring_extended and not pinky_extended
    )
    two_finger_active = (
        index_extended and middle_extended and not ring_extended and not pinky_extended
    )
    volume_active_posture = (
        not index_extended and not middle_extended and ring_extended and pinky_extended
    )
    return cursor_active, two_finger_active, volume_active_posture


# --- 1. ring+pinky distance -> volume mapping -------------------------------

def test_measurements_computes_ring_pinky_ratio():
    m = _measurements(VOLUME_HAND)
    assert m.hand_relative_ring_pinky_ratio is not None
    assert m.ring_pinky_distance_px is not None
    assert m.ring_pinky_distance_px > 0


def test_ring_pinky_ratio_maps_to_volume_via_volume_controller():
    """Proves the (unmodified) VolumeController correctly maps a ring-pinky
    -sourced ratio end to end, using a configured range analogous to what
    run_probe.py now supplies at construction time."""
    controller = VolumeController(
        VolumeConfig(enabled=True, dry_run=True, ratio_low=0.0, ratio_high=0.5)
    )

    m = _measurements(VOLUME_HAND)
    ratio = m.hand_relative_ring_pinky_ratio

    result = controller.process(ratio=ratio, active=True)
    assert result.target_percent is not None
    assert 0.0 <= result.target_percent <= 100.0


# --- 2. ring+pinky volume activates only in the volume posture -------------

def test_volume_posture_true_only_for_ring_pinky_combination():
    for name, hand in [
        ("cursor", CURSOR_HAND),
        ("scroll", SCROLL_HAND),
        ("fist", FIST_HAND),
        ("open_palm", OPEN_PALM_HAND),
    ]:
        _, _, volume_active = postures(hand)
        assert volume_active is False, f"{name} posture must not activate volume"

    _, _, volume_active = postures(VOLUME_HAND)
    assert volume_active is True


# --- 3 & 4. open palm does not scroll / does not change volume -------------

def test_open_palm_does_not_scroll():
    _, scroll_active, _ = postures(OPEN_PALM_HAND)
    assert scroll_active is False


def test_open_palm_does_not_change_volume():
    _, _, volume_active = postures(OPEN_PALM_HAND)
    assert volume_active is False


def test_open_palm_is_also_not_cursor_active():
    """Not explicitly required, but falls out of the strict posture
    combinations -- worth asserting since it's the actual NEUTRAL behavior."""
    cursor_active, _, _ = postures(OPEN_PALM_HAND)
    assert cursor_active is False


# --- 5. index+middle scroll does not change volume --------------------------

def test_scroll_posture_does_not_change_volume():
    _, scroll_active, volume_active = postures(SCROLL_HAND)
    assert scroll_active is True
    assert volume_active is False


# --- 6. ring+pinky volume does not scroll -----------------------------------

def test_volume_posture_does_not_scroll():
    _, scroll_active, volume_active = postures(VOLUME_HAND)
    assert volume_active is True
    assert scroll_active is False


# --- 7. index-only is cursor only -------------------------------------------

def test_index_only_is_cursor_only():
    cursor_active, scroll_active, volume_active = postures(CURSOR_HAND)
    assert cursor_active is True
    assert scroll_active is False
    assert volume_active is False


# --- Supplementary: full mutual-exclusivity matrix, all five postures ------

def test_at_most_one_control_active_per_posture():
    for hand in (CURSOR_HAND, SCROLL_HAND, VOLUME_HAND, FIST_HAND, OPEN_PALM_HAND):
        active_flags = postures(hand)
        assert sum(1 for flag in active_flags if flag) <= 1, (
            f"more than one control active for posture {hand}: {active_flags}"
        )


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
