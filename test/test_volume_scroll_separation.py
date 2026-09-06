"""Focused tests for the Volume <-> TWO_FINGER_SCROLL separation fix.

Root cause (see run_probe.py comment at the volume gate): OPEN's safeguard
only checks index-finger extension, so OPEN can be confirmed while
TWO_FINGER_SCROLL (index+middle extended) is simultaneously active. Volume
was gated purely on confirmed == "OPEN", so it fired during real two-finger
scrolling. Fix: the volume gate now also requires `not two_finger_active`.

These tests exercise the exact gate expression used in run_probe.py's
run() loop, applied directly to VolumeController -- no camera needed, and
no change to VolumeController's own logic (it already accepts an arbitrary
`active` boolean; only the caller-side expression changed).
"""

from __future__ import annotations

import sys
from pathlib import Path

PROBE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROBE_DIR))

REPO_ROOT = PROBE_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.controls.volume_controller import VolumeController, VolumeConfig


def gate(confirmed: str, actions_allowed: bool, two_finger_active: bool) -> bool:
    """The exact expression from run_probe.py's volume_controller.process() call."""
    return (confirmed == "OPEN") and actions_allowed and not two_finger_active


def test_normal_open_volume_gesture_still_activates_volume():
    """Not scrolling: OPEN + ACTIVE must still activate volume, unchanged."""
    controller = VolumeController(VolumeConfig(enabled=True, dry_run=True))

    active = gate(confirmed="OPEN", actions_allowed=True, two_finger_active=False)
    assert active is True

    result = controller.process(ratio=0.90, active=active)
    assert result.active is True
    assert result.target_percent is not None


def test_two_finger_scroll_cannot_activate_volume():
    """This is the reported bug: OPEN confirmed while index+middle are both
    extended (two_finger_active=True) must NOT activate volume."""
    controller = VolumeController(VolumeConfig(enabled=True, dry_run=True))

    active = gate(confirmed="OPEN", actions_allowed=True, two_finger_active=True)
    assert active is False

    result = controller.process(ratio=0.90, active=active)
    assert result.active is False
    assert result.executed is False
    assert result.target_percent is None


def test_volume_resumes_once_two_finger_scroll_ends():
    """Regression against over-blocking: as soon as two_finger_active drops
    back to False (scroll ended) with OPEN still confirmed, volume must be
    activatable again -- this isn't a latched/sticky block."""
    controller = VolumeController(VolumeConfig(enabled=True, dry_run=True))

    scrolling_active = gate(confirmed="OPEN", actions_allowed=True, two_finger_active=True)
    assert scrolling_active is False
    controller.process(ratio=0.90, active=scrolling_active)

    resumed_active = gate(confirmed="OPEN", actions_allowed=True, two_finger_active=False)
    assert resumed_active is True

    result = controller.process(ratio=0.90, active=resumed_active)
    assert result.active is True
    assert result.target_percent is not None


def test_paused_and_scrolling_together_still_blocks_volume():
    """Both blockers present at once (paused AND scrolling) must still
    block -- confirms the added clause composes correctly with the
    existing actions_allowed gate rather than overriding it."""
    controller = VolumeController(VolumeConfig(enabled=True, dry_run=True))

    active = gate(confirmed="OPEN", actions_allowed=False, two_finger_active=True)
    assert active is False

    result = controller.process(ratio=0.90, active=active)
    assert result.active is False


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
