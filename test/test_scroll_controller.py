"""Deterministic tests for the Design B ScrollController."""

from unittest.mock import MagicMock

from src.controls.scroll_controller import ScrollController, ScrollConfig


def test_up_orientation_requires_confirmation_then_scrolls():
    adapter = MagicMock()
    controller = ScrollController(
        ScrollConfig(confirmation_frames=3, frame_interval=3, scroll_step=1),
        scroll_adapter=adapter,
    )

    assert controller.process(True, -0.8).scroll_amount == 0
    assert controller.process(True, -0.8).scroll_amount == 0
    assert controller.process(True, -0.8).scroll_amount == 0
    assert controller.state == "UP"
    assert adapter.scroll.call_count == 0

    assert controller.process(True, -0.8).scroll_amount == 0
    result = controller.process(True, -0.8)

    assert result.scroll_amount == 1
    assert result.executed is True
    adapter.scroll.assert_called_once_with(1)


def test_down_orientation_produces_negative_scroll():
    adapter = MagicMock()
    controller = ScrollController(
        ScrollConfig(confirmation_frames=1, frame_interval=1, scroll_step=1),
        scroll_adapter=adapter,
    )

    result = controller.process(True, 0.8)

    assert result.state == "DOWN"
    assert result.scroll_amount == -1
    assert result.executed is True
    adapter.scroll.assert_called_once_with(-1)


def test_neutral_orientation_stops_immediately():
    adapter = MagicMock()
    controller = ScrollController(
        ScrollConfig(confirmation_frames=1, frame_interval=1),
        scroll_adapter=adapter,
    )

    controller.process(True, -0.8)
    assert controller.state == "UP"

    result = controller.process(True, 0.0)

    assert result.state == "NEUTRAL"
    assert result.scroll_amount == 0


def test_hysteresis_prevents_boundary_flicker():
    controller = ScrollController(
        ScrollConfig(
            up_threshold=-0.50,
            down_threshold=0.50,
            hysteresis=0.10,
            confirmation_frames=1,
        )
    )

    controller.process(True, -0.60)
    assert controller.state == "UP"

    controller.process(True, -0.45)
    assert controller.state == "UP"

    controller.process(True, -0.35)
    assert controller.state == "NEUTRAL"


def test_one_finger_drop_stops_immediately():
    controller = ScrollController(ScrollConfig(confirmation_frames=1))

    controller.process(True, -0.8)
    assert controller.state == "UP"

    result = controller.process(False, None, tracking_lost=False)

    assert result.scroll_amount == 0
    assert controller.state == "NEUTRAL"
    assert controller.missing_frames == 0


def test_tracking_loss_stops_output_but_has_grace_period():
    controller = ScrollController(
        ScrollConfig(grace_frames=2, confirmation_frames=1, frame_interval=1)
    )

    controller.process(True, -0.8)
    assert controller.state == "UP"

    first = controller.process(False, None, tracking_lost=True)
    assert first.scroll_amount == 0
    assert controller.missing_frames == 1
    assert controller.state == "NEUTRAL"

    second = controller.process(False, None, tracking_lost=True)
    assert second.scroll_amount == 0
    assert controller.missing_frames == 2

    third = controller.process(False, None, tracking_lost=True)
    assert third.scroll_amount == 0
    assert controller.missing_frames == 0
    assert controller.state == "NEUTRAL"


def test_tracking_recovery_requires_fresh_direction_confirmation():
    controller = ScrollController(
        ScrollConfig(grace_frames=2, confirmation_frames=2, frame_interval=1)
    )

    controller.process(True, -0.8)
    controller.process(True, -0.8)
    assert controller.state == "UP"

    controller.process(False, None, tracking_lost=True)
    assert controller.state == "NEUTRAL"

    first = controller.process(True, -0.8)
    assert first.state == "NEUTRAL"

    second = controller.process(True, -0.8)
    assert second.state == "UP"


def test_stable_continuous_orientation_produces_consistent_ticks():
    adapter = MagicMock()
    controller = ScrollController(
        ScrollConfig(confirmation_frames=1, frame_interval=3, scroll_step=1),
        scroll_adapter=adapter,
    )

    amounts = [
        controller.process(True, -0.8).scroll_amount
        for _ in range(12)
    ]

    assert amounts == [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]
    assert adapter.scroll.call_count == 4
    assert all(abs(amount) <= 1 for amount in amounts)


def test_direction_reversal_requires_new_direction_confirmation():
    controller = ScrollController(
        ScrollConfig(confirmation_frames=3, frame_interval=1)
    )

    for _ in range(3):
        controller.process(True, -0.8)
    assert controller.state == "UP"

    assert controller.process(True, 0.8).state == "NEUTRAL"
    assert controller.process(True, 0.8).state == "NEUTRAL"
    assert controller.process(True, 0.8).state == "NEUTRAL"
    assert controller.process(True, 0.8).state == "DOWN"


def test_maximum_scroll_limit_is_respected():
    adapter = MagicMock()
    controller = ScrollController(
        ScrollConfig(
            confirmation_frames=1,
            frame_interval=1,
            scroll_step=50,
            max_scroll=6,
        ),
        scroll_adapter=adapter,
    )

    result = controller.process(True, -0.8)

    assert result.scroll_amount == 6
    adapter.scroll.assert_called_once_with(6)


def test_dry_run_never_executes_os_scroll():
    adapter = MagicMock()
    controller = ScrollController(
        ScrollConfig(
            confirmation_frames=1,
            frame_interval=1,
            scroll_step=1,
            dry_run=True,
        ),
        scroll_adapter=adapter,
    )

    result = controller.process(True, -0.8)

    assert result.scroll_amount == 1
    assert result.executed is False
    assert result.mode == "dry-run"
    adapter.scroll.assert_not_called()


def test_disabled_never_executes_os_scroll():
    adapter = MagicMock()
    controller = ScrollController(
        ScrollConfig(
            confirmation_frames=1,
            frame_interval=1,
            scroll_step=1,
            enabled=False,
        ),
        scroll_adapter=adapter,
    )

    result = controller.process(True, -0.8)

    assert result.scroll_amount == 1
    assert result.executed is False
    assert result.mode == "disabled"
    adapter.scroll.assert_not_called()


def test_no_two_finger_state_produces_no_scroll():
    adapter = MagicMock()
    controller = ScrollController(
        ScrollConfig(confirmation_frames=1, frame_interval=1),
        scroll_adapter=adapter,
    )

    result = controller.process(False, None)

    assert result.active is False
    assert result.scroll_amount == 0
    assert result.executed is False
    adapter.scroll.assert_not_called()


def test_orientation_calculation_matches_expected_direction():
    from src.controls.scroll_controller import DummyLandmark

    points = [DummyLandmark(0.0, 0.0) for _ in range(13)]
    points[5] = DummyLandmark(0.45, 0.5)
    points[9] = DummyLandmark(0.55, 0.5)
    points[8] = DummyLandmark(0.45, 0.4)
    points[12] = DummyLandmark(0.55, 0.4)

    controller = ScrollController()
    assert controller.calculate_ry(points) < 0
