"""Orientation-based two-finger continuous scroll controller.

Design B:
- Index + middle extended selects scroll mode.
- Finger orientation determines direction.
- UP/DOWN must be confirmed for several frames before scrolling starts.
- Hysteresis prevents direction flicker near the thresholds.
- Scrolling is emitted at a fixed frame interval instead of every frame.
- Neutral orientation and a known one-finger state stop immediately.
- Temporary complete tracking loss stops output immediately and receives
  a short grace period before the controller fully resets.

The main probe calculates normalized orientation Ry and passes it here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class ScrollConfig:
    """Configuration for orientation-based continuous scrolling."""

    up_threshold: float = -0.55
    down_threshold: float = 0.55
    hysteresis: float = 0.10
    confirmation_frames: int = 3
    frame_interval: int = 3

    # Conservative starting point for physical testing.
    scroll_step: int = 1
    max_scroll: int = 6

    grace_frames: int = 3

    # Kept because the existing probe supplies these fields.
    enabled: bool = True
    dry_run: bool = False


@dataclass
class ScrollResult:
    """Result of processing one camera frame."""

    active: bool
    delta_y: float
    scroll_amount: int
    executed: bool
    mode: str
    state: str


class DummyLandmark:
    """Small landmark helper retained for deterministic tests."""

    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y


class ScrollController:
    """Convert two-finger orientation into controlled OS scroll ticks."""

    def __init__(
        self,
        config: Optional[ScrollConfig] = None,
        scroll_adapter: Any = None,
    ) -> None:
        self.config = config or ScrollConfig()
        self.adapter = scroll_adapter

        self.state = "NEUTRAL"
        self.candidate_state = "NEUTRAL"
        self.candidate_count = 0
        self.frame_counter = 0
        self.missing_frames = 0
        self.last_confirmed_state = "NEUTRAL"

    def calculate_ry(self, landmarks) -> float:
        """Calculate normalized vertical orientation from landmarks 5, 8, 9, 12."""

        p5 = landmarks[5]
        p8 = landmarks[8]
        p9 = landmarks[9]
        p12 = landmarks[12]

        mcp_mid_x = (p5.x + p9.x) / 2.0
        mcp_mid_y = (p5.y + p9.y) / 2.0
        tip_mid_x = (p8.x + p12.x) / 2.0
        tip_mid_y = (p8.y + p12.y) / 2.0

        vx = tip_mid_x - mcp_mid_x
        vy = tip_mid_y - mcp_mid_y
        norm = math.hypot(vx, vy)

        if norm < 1e-6:
            return 0.0

        return vy / norm

    def _determine_raw_direction(self, ry: float) -> str:
        """Apply hysteresis around the current confirmed direction."""

        if self.state == "UP":
            if ry > self.config.up_threshold + self.config.hysteresis:
                return "NEUTRAL"
            return "UP"

        if self.state == "DOWN":
            if ry < self.config.down_threshold - self.config.hysteresis:
                return "NEUTRAL"
            return "DOWN"

        if ry < self.config.up_threshold:
            return "UP"

        if ry > self.config.down_threshold:
            return "DOWN"

        return "NEUTRAL"

    def process(
        self,
        two_finger_active: bool,
        ry: Optional[float],
        tracking_lost: bool = False,
    ) -> ScrollResult:
        """Process one frame of orientation-based scroll input.

        Tracking loss is a fail-stop: no scroll is emitted while the hand is
        unavailable. A short grace period prevents a brief dropout from
        becoming a permanent reset.

        A known one-finger state is an immediate stop and does not use the
        tracking-loss grace period.
        """

        if tracking_lost:
            self.missing_frames += 1
            self._stop_active_scroll()

            if self.missing_frames > max(0, self.config.grace_frames):
                self.reset()

            return self._result(
                active=False,
                ry=None,
                scroll_amount=0,
                executed=False,
            )

        self.missing_frames = 0

        if not two_finger_active or ry is None:
            self._stop_active_scroll()
            return self._result(
                active=two_finger_active,
                ry=ry,
                scroll_amount=0,
                executed=False,
            )

        raw_direction = self._determine_raw_direction(ry)

        if raw_direction == "NEUTRAL":
            self._stop_active_scroll()
            return self._result(
                active=True,
                ry=ry,
                scroll_amount=0,
                executed=False,
            )

        # Direction confirmation also acts as engagement debounce because
        # counting starts only with two fingers + a non-neutral orientation.
        if raw_direction == self.candidate_state:
            self.candidate_count += 1
        else:
            self.candidate_state = raw_direction
            self.candidate_count = 1

        confirmation_frames = max(1, self.config.confirmation_frames)

        if self.candidate_count >= confirmation_frames:
            self.state = raw_direction
            self.last_confirmed_state = raw_direction

        scroll_amount = 0
        executed = False

        if self.state in ("UP", "DOWN"):
            self.frame_counter += 1
            frame_interval = max(1, self.config.frame_interval)

            if self.frame_counter >= frame_interval:
                self.frame_counter = 0
                scroll_amount, executed = self._emit_scroll(self.state)

        return self._result(
            active=True,
            ry=ry,
            scroll_amount=scroll_amount,
            executed=executed,
        )

    def process_frame(
        self,
        landmarks,
        is_two_finger_gesture: bool = True,
    ) -> ScrollResult:
        """Compatibility wrapper for callers that still provide landmarks."""

        if landmarks is None:
            return self.process(
                two_finger_active=False,
                ry=None,
                tracking_lost=True,
            )

        if not is_two_finger_gesture:
            return self.process(
                two_finger_active=False,
                ry=None,
                tracking_lost=False,
            )

        return self.process(
            two_finger_active=True,
            ry=self.calculate_ry(landmarks),
            tracking_lost=False,
        )

    def _emit_scroll(self, direction: str) -> tuple[int, bool]:
        """Emit one bounded OS scroll step."""

        configured_step = abs(int(self.config.scroll_step))
        maximum = abs(int(self.config.max_scroll))

        if configured_step == 0 or maximum == 0:
            return 0, False

        amount = min(configured_step, maximum)
        if direction == "DOWN":
            amount = -amount

        if not self.config.enabled or self.config.dry_run:
            return amount, False

        adapter = self.adapter
        if adapter is None:
            try:
                import pyautogui
            except Exception:
                return amount, False
            adapter = pyautogui

        adapter.scroll(amount)
        return amount, True

    def _stop_active_scroll(self) -> None:
        """Stop output and clear pending direction confirmation."""

        self.state = "NEUTRAL"
        self.candidate_state = "NEUTRAL"
        self.candidate_count = 0
        self.frame_counter = 0

    def _result(
        self,
        active: bool,
        ry: Optional[float],
        scroll_amount: int,
        executed: bool,
    ) -> ScrollResult:
        return ScrollResult(
            active=active,
            delta_y=0.0 if ry is None else ry,
            scroll_amount=scroll_amount,
            executed=executed,
            mode=self._mode(),
            state=self.state,
        )

    def _mode(self) -> str:
        if not self.config.enabled:
            return "disabled"
        if self.config.dry_run:
            return "dry-run"
        return "real-scroll"

    def reset(self) -> None:
        """Completely reset state after prolonged tracking loss."""

        self._stop_active_scroll()
        self.missing_frames = 0
        self.last_confirmed_state = "NEUTRAL"

    def close(self) -> None:
        self.reset()
