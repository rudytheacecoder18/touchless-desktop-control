import math
from dataclasses import dataclass
from typing import Optional, Any


@dataclass
class ScrollConfig:
    up_threshold: float = -0.55
    down_threshold: float = 0.55
    hysteresis: float = 0.10
    confirmation_frames: int = 3
    frame_interval: int = 3
    scroll_step: int = 50
    max_scroll: int = 300
    grace_frames: int = 3
    dry_run: bool = False


class DummyLandmark:
    """Helper class for creating landmark coordinates in tests or scripts."""
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y


class ScrollController:
    """Design B Orientation-Based Continuous Scroll Controller.
    
    Landmarks used:
    - 5:  Index MCP
    - 8:  Index Tip
    - 9:  Middle MCP
    - 12: Middle Tip
    """

    def __init__(self, config: Optional[ScrollConfig] = None, scroll_adapter: Any = None):
        self.config = config or ScrollConfig()
        self.adapter = scroll_adapter
        self.state = "NEUTRAL"  # Active confirmed state: "UP", "DOWN", "NEUTRAL"
        self.candidate_state = "NEUTRAL"
        self.candidate_count = 0
        self.frame_counter = 0
        self.missing_frames = 0

    def calculate_ry(self, landmarks) -> float:
        """Calculates normalized Y component of orientation vector from MCP to TIP midpoints."""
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
        if norm == 0:
            return 0.0
        return vy / norm

    def _determine_raw_direction(self, ry: float) -> str:
        """Determines orientation direction applying hysteresis."""
        if self.state == "UP":
            if ry > (self.config.up_threshold + self.config.hysteresis):
                return "NEUTRAL"
            return "UP"
        elif self.state == "DOWN":
            if ry < (self.config.down_threshold - self.config.hysteresis):
                return "NEUTRAL"
            return "DOWN"
        else:
            if ry < self.config.up_threshold:
                return "UP"
            elif ry > self.config.down_threshold:
                return "DOWN"
            return "NEUTRAL"

    def process_frame(self, landmarks, is_two_finger_gesture: bool = True) -> Optional[str]:
        """Processes landmark inputs per camera frame.
        
        Returns:
            Current scroll state string ("UP", "DOWN", "NEUTRAL") or None if invalid/grace.
        """
        if landmarks is None or not is_two_finger_gesture:
            self.missing_frames += 1
            if self.missing_frames > self.config.grace_frames:
                self.reset()
            else:
                self._stop_active_scroll()
            return None

        self.missing_frames = 0
        ry = self.calculate_ry(landmarks)
        raw_dir = self._determine_raw_direction(ry)

        # Immediate stop on neutral orientation
        if raw_dir == "NEUTRAL":
            self._stop_active_scroll()
            return "NEUTRAL"

        # Temporal confirmation for non-neutral directions
        if raw_dir == self.candidate_state:
            self.candidate_count += 1
        else:
            self.candidate_state = raw_dir
            self.candidate_count = 1

        if self.candidate_count >= self.config.confirmation_frames:
            self.state = raw_dir

        # Continuous rate-limited scroll execution
        if self.state in ("UP", "DOWN"):
            self.frame_counter += 1
            if self.frame_counter >= self.config.frame_interval:
                self.frame_counter = 0
                self._emit_scroll(self.state)

        return self.state

    def _stop_active_scroll(self):
        self.state = "NEUTRAL"
        self.candidate_state = "NEUTRAL"
        self.candidate_count = 0
        self.frame_counter = 0

    def _emit_scroll(self, direction: str):
        step = self.config.scroll_step if direction == "UP" else -self.config.scroll_step
        clamped_step = max(-self.config.max_scroll, min(self.config.max_scroll, step))
        if not self.config.dry_run and self.adapter is not None:
            self.adapter.scroll(clamped_step)

    def reset(self):
        self._stop_active_scroll()
        self.missing_frames = 0