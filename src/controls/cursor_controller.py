"""Modular cursor controller for mapping index fingertip camera coordinates to OS mouse movement."""

from __future__ import annotations

from dataclasses import dataclass
import sys
from typing import Optional, Tuple

try:
    import pyautogui

    pyautogui.PAUSE = 0.0
    pyautogui.FAILSAFE = True
    HAS_PYAUTOGUI = True
except ImportError:
    HAS_PYAUTOGUI = False

try:
    from src.controls.calibration import DiagnosticAffineCalibrator
except (ImportError, ModuleNotFoundError):
    try:
        from .calibration import DiagnosticAffineCalibrator
    except (ImportError, ModuleNotFoundError):
        from calibration import DiagnosticAffineCalibrator


@dataclass
class CursorMappingConfig:
    """Configurable bounding region in normalized camera space [0.0, 1.0]."""

    cam_min_x: float = 0.15
    cam_max_x: float = 0.85
    cam_min_y: float = 0.15
    cam_max_y: float = 0.85


class CursorController:
    """Translates normalized index fingertip coordinates to OS cursor positions."""

    def __init__(
        self,
        config: Optional[CursorMappingConfig] = None,
        calibrator: Optional[DiagnosticAffineCalibrator] = None,
        enabled: bool = False,
    ) -> None:
        self.config = config or CursorMappingConfig()
        self.enabled = enabled
        self._screen_width = 1920
        self._screen_height = 1080

        if HAS_PYAUTOGUI:
            self._screen_width, self._screen_height = pyautogui.size()
        else:
            print(
                "WARNING: pyautogui module is not installed. Cursor controller running in dry-run mode.",
                file=sys.stderr,
            )

        self.calibrator = calibrator or DiagnosticAffineCalibrator(
            screen_width=self._screen_width, screen_height=self._screen_height
        )

    @property
    def screen_size(self) -> Tuple[int, int]:
        return self._screen_width, self._screen_height

    def toggle_enabled(self) -> bool:
        """Toggle active cursor control on or off."""
        self.enabled = not self.enabled
        return self.enabled

    def set_enabled(self, state: bool) -> None:
        """Explicitly set cursor control active state."""
        self.enabled = state

    def map_to_screen(self, norm_x: float, norm_y: float) -> Tuple[int, int]:
        """Map camera normalized coordinates [0.0, 1.0] to screen pixel coordinates."""
        if self.calibrator and self.calibrator.is_calibrated:
            return self.calibrator.map_to_screen(norm_x, norm_y)

        cfg = self.config

        clamped_x = max(cfg.cam_min_x, min(norm_x, cfg.cam_max_x))
        clamped_y = max(cfg.cam_min_y, min(norm_y, cfg.cam_max_y))

        range_x = max(cfg.cam_max_x - cfg.cam_min_x, 1e-6)
        range_y = max(cfg.cam_max_y - cfg.cam_min_y, 1e-6)

        rel_x = (clamped_x - cfg.cam_min_x) / range_x
        rel_y = (clamped_y - cfg.cam_min_y) / range_y

        rel_x = max(0.0, min(rel_x, 1.0))
        rel_y = max(0.0, min(rel_y, 1.0))

        screen_x = int(rel_x * (self._screen_width - 1))
        screen_y = int(rel_y * (self._screen_height - 1))

        screen_x = max(0, min(screen_x, self._screen_width - 1))
        screen_y = max(0, min(screen_y, self._screen_height - 1))

        return screen_x, screen_y

    def update_cursor(
        self, norm_x: Optional[float], norm_y: Optional[float]
    ) -> Optional[Tuple[int, int]]:
        """Move OS cursor if landmark is present and tracking is enabled."""
        if not self.enabled or norm_x is None or norm_y is None:
            return None

        screen_x, screen_y = self.map_to_screen(norm_x, norm_y)

        if HAS_PYAUTOGUI:
            pyautogui.moveTo(screen_x, screen_y, _pause=False)

        return screen_x, screen_y