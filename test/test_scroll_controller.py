import pytest
from unittest.mock import MagicMock
from src.controls.scroll_controller import ScrollController, ScrollConfig, DummyLandmark


def make_landmarks(ry_val: float):
    """Generates landmark list producing exact target Ry orientation value."""
    # MCP midpoint at (0.5, 0.5)
    # Vector length set to 0.1 for norm stability
    vy = ry_val * 0.1
    vx_sq = max(0.0, 0.01 - vy**2)
    vx = vx_sq ** 0.5

    return [
        DummyLandmark(0.0, 0.0),  # 0
        DummyLandmark(0.0, 0.0),  # 1
        DummyLandmark(0.0, 0.0),  # 2
        DummyLandmark(0.0, 0.0),  # 3
        DummyLandmark(0.0, 0.0),  # 4
        DummyLandmark(0.48, 0.5), # 5  Index MCP
        DummyLandmark(0.0, 0.0),  # 6
        DummyLandmark(0.0, 0.0),  # 7
        DummyLandmark(0.48 + vx, 0.5 + vy), # 8 Index Tip
        DummyLandmark(0.52, 0.5), # 9  Middle MCP
        DummyLandmark(0.0, 0.0),  # 10
        DummyLandmark(0.0, 0.0),  # 11
        DummyLandmark(0.52 + vx, 0.5 + vy), # 12 Middle Tip
    ]


def test_up_orientation_confirmation_and_scrolling():
    adapter = MagicMock()
    config = ScrollConfig(confirmation_frames=3, frame_interval=3, scroll_step=50)
    controller = ScrollController(config=config, scroll_adapter=adapter)
    landmarks_up = make_landmarks(-0.8)

    # Frame 1: Candidate UP, count 1
    st = controller.process_frame(landmarks_up, True)
    assert st == "NEUTRAL"
    assert adapter.scroll.call_count == 0

    # Frame 2: Candidate UP, count 2
    st = controller.process_frame(landmarks_up, True)
    assert st == "NEUTRAL"
    assert adapter.scroll.call_count == 0

    # Frame 3: Confirmed UP, frame count 1
    st = controller.process_frame(landmarks_up, True)
    assert st == "UP"
    assert adapter.scroll.call_count == 0

    # Frame 4: Confirmed UP, frame count 2
    st = controller.process_frame(landmarks_up, True)
    assert st == "UP"
    assert adapter.scroll.call_count == 0

    # Frame 5: Confirmed UP, frame count 3 -> Trigger scroll
    st = controller.process_frame(landmarks_up, True)
    assert st == "UP"
    assert adapter.scroll.call_count == 1
    adapter.scroll.assert_called_with(50)


def test_down_orientation():
    adapter = MagicMock()
    config = ScrollConfig(confirmation_frames=1, frame_interval=1, scroll_step=50)
    controller = ScrollController(config=config, scroll_adapter=adapter)
    landmarks_down = make_landmarks(0.8)

    st = controller.process_frame(landmarks_down, True)
    assert st == "DOWN"
    assert adapter.scroll.call_count == 1
    adapter.scroll.assert_called_with(-50)


def test_neutral_orientation_immediate_stop():
    adapter = MagicMock()
    config = ScrollConfig(confirmation_frames=1, frame_interval=1)
    controller = ScrollController(config=config, scroll_adapter=adapter)

    controller.process_frame(make_landmarks(-0.8), True)
    assert controller.state == "UP"

    # Transition to neutral orientation
    st = controller.process_frame(make_landmarks(0.0), True)
    assert st == "NEUTRAL"
    assert controller.state == "NEUTRAL"


def test_hysteresis():
    config = ScrollConfig(up_threshold=-0.50, hysteresis=0.10, confirmation_frames=1)
    controller = ScrollController(config=config)

    # Enter UP (< -0.50)
    controller.process_frame(make_landmarks(-0.60), True)
    assert controller.state == "UP"

    # Small fluctuation above threshold (-0.45) but below exit (-0.40) -> Stay UP
    controller.process_frame(make_landmarks(-0.45), True)
    assert controller.state == "UP"

    # Cross exit threshold (-0.35 > -0.40) -> Drop to NEUTRAL
    controller.process_frame(make_landmarks(-0.35), True)
    assert controller.state == "NEUTRAL"


def test_one_finger_drop_immediate_stop():
    config = ScrollConfig(confirmation_frames=1)
    controller = ScrollController(config=config)

    controller.process_frame(make_landmarks(-0.8), is_two_finger_gesture=True)
    assert controller.state == "UP"

    # One finger drops
    st = controller.process_frame(make_landmarks(-0.8), is_two_finger_gesture=False)
    assert st is None
    assert controller.state == "NEUTRAL"


def test_tracking_loss_grace_behavior():
    config = ScrollConfig(grace_frames=2, confirmation_frames=1)
    controller = ScrollController(config=config)

    controller.process_frame(make_landmarks(-0.8), True)
    assert controller.state == "UP"

    # Frame missing 1 (grace)
    st1 = controller.process_frame(None, False)
    assert st1 is None
    assert controller.missing_frames == 1

    # Hand returns
    controller.process_frame(make_landmarks(-0.8), True)
    assert controller.missing_frames == 0

    # Frames missing 1, 2, 3 -> Reset triggers after grace limit (2)
    controller.process_frame(None, False)
    controller.process_frame(None, False)
    controller.process_frame(None, False)
    assert controller.missing_frames == 3
    assert controller.state == "NEUTRAL"


def test_max_scroll_clamping():
    adapter = MagicMock()
    config = ScrollConfig(scroll_step=500, max_scroll=200, confirmation_frames=1, frame_interval=1)
    controller = ScrollController(config=config, scroll_adapter=adapter)

    controller.process_frame(make_landmarks(-0.8), True)
    adapter.scroll.assert_called_with(200)


def test_dry_run_never_scrolls():
    adapter = MagicMock()
    config = ScrollConfig(dry_run=True, confirmation_frames=1, frame_interval=1)
    controller = ScrollController(config=config, scroll_adapter=adapter)

    controller.process_frame(make_landmarks(-0.8), True)
    assert adapter.scroll.call_count == 0