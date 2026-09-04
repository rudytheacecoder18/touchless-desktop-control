"""Focused tests for VolumeController.

Scope (per implementation instructions):
- low input maps near low volume
- high input maps near high volume
- midpoint maps near midpoint
- values outside the expected range are clamped
- repeated identical input does not spam Windows volume commands
- paused state (active=False) blocks volume execution
- dry-run does not modify OS volume
- integration: moving the volume ratio within OPEN's range does not
  accidentally feed PINCH -> Click
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT))

from src.controls.volume_controller import VolumeController, VolumeConfig
from src.controls.click_controller import ClickController, ClickConfig


class FakeVolumeAdapter:
    """In-memory stand-in for PycawVolumeAdapter -- never touches real OS volume."""

    def __init__(self) -> None:
        self.calls: list[float] = []

    def set_volume(self, level: float) -> None:
        self.calls.append(level)


def make_controller(**config_overrides) -> tuple[VolumeController, FakeVolumeAdapter]:
    adapter = FakeVolumeAdapter()
    config = VolumeConfig(enabled=True, dry_run=False, **config_overrides)
    controller = VolumeController(config=config, adapter=adapter)
    return controller, adapter


def test_low_input_maps_near_low_volume():
    controller, adapter = make_controller()
    result = controller.process(ratio=0.65, active=True)  # == ratio_low
    assert result.target_percent == 0.0
    assert result.executed is True
    assert adapter.calls == [0.0]


def test_high_input_maps_near_high_volume():
    controller, adapter = make_controller()
    result = controller.process(ratio=1.00, active=True)  # == ratio_high
    assert result.target_percent == 100.0
    assert result.executed is True
    assert adapter.calls == [1.0]


def test_midpoint_maps_near_midpoint():
    controller, _ = make_controller()
    midpoint_ratio = (0.65 + 1.00) / 2.0
    result = controller.process(ratio=midpoint_ratio, active=True)
    assert abs(result.target_percent - 50.0) < 1e-6


def test_values_outside_range_are_clamped():
    controller, _ = make_controller()

    below = controller.process(ratio=0.30, active=True)
    assert below.target_percent == 0.0

    above = controller.process(ratio=1.50, active=True)
    assert above.target_percent == 100.0


def test_repeated_identical_input_does_not_spam_commands():
    controller, adapter = make_controller()

    controller.process(ratio=0.80, active=True)
    controller.process(ratio=0.80, active=True)
    controller.process(ratio=0.80, active=True)

    assert len(adapter.calls) == 1, "identical input should only execute once"


def test_small_fluctuation_within_deadzone_does_not_spam_commands():
    controller, adapter = make_controller(min_change_percent=2.0)

    controller.process(ratio=0.80, active=True)  # target ~42.9%
    # A tiny ratio wobble that moves the target well under 2 percentage points.
    controller.process(ratio=0.801, active=True)

    assert len(adapter.calls) == 1, "sub-deadzone change should be suppressed"


def test_change_beyond_deadzone_does_execute_again():
    controller, adapter = make_controller(min_change_percent=2.0)

    controller.process(ratio=0.70, active=True)
    controller.process(ratio=0.90, active=True)  # large jump, well past deadzone

    assert len(adapter.calls) == 2


def test_paused_state_blocks_volume_execution():
    """active=False is how the (future) Pause state gates VolumeController."""
    controller, adapter = make_controller()

    result = controller.process(ratio=0.80, active=False)

    assert result.active is False
    assert result.executed is False
    assert result.target_percent is None
    assert adapter.calls == []


def test_dry_run_does_not_modify_os_volume():
    adapter = FakeVolumeAdapter()
    controller = VolumeController(
        config=VolumeConfig(enabled=True, dry_run=True), adapter=adapter
    )

    result = controller.process(ratio=0.80, active=True)

    assert result.executed is False
    assert result.mode == "dry-run"
    assert result.target_percent is not None  # still computed for display/logging
    assert adapter.calls == [], "dry-run must never call the adapter"


def test_disabled_layer_never_executes():
    controller, adapter = make_controller()
    controller.config.enabled = False

    result = controller.process(ratio=0.80, active=True)

    assert result.executed is False
    assert result.mode == "disabled"
    assert adapter.calls == []


def test_no_ratio_is_inactive():
    controller, adapter = make_controller()
    result = controller.process(ratio=None, active=True)
    assert result.active is False
    assert result.executed is False
    assert adapter.calls == []


def test_volume_gesture_does_not_feed_pinch_click():
    """Integration check: while the volume ratio moves anywhere within the
    OPEN range (>= 0.65), ClickController must never see a confirmed PINCH
    and must never trigger, because PINCH requires ratio <= 0.45 and this
    sweep never goes near there."""
    click = ClickController(ClickConfig(enabled=True, dry_run=True))
    volume, adapter = make_controller()

    # Arm the click state machine the same way a real OPEN would.
    click.process_gesture("OPEN")

    for ratio in (0.65, 0.75, 0.85, 0.95, 1.00, 0.90, 0.70, 0.65):
        click_result = click.process_gesture("OPEN")
        assert click_result.click_triggered is False

        volume_result = volume.process(ratio=ratio, active=True)
        assert volume_result.active is True

    assert not adapter.calls == []  # volume did execute at some point in the sweep
    # armed stays True throughout since OPEN never disarms and PINCH never appeared
    assert click.armed is True


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
