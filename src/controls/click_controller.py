"""Interaction layer: PINCH ENTER -> LEFT CLICK.

This module is intentionally isolated from gesture detection. It consumes
only the already-confirmed gesture string produced by LiveSignalProcessor
("NO HAND" / "UNKNOWN" / "OPEN" / "PINCH") and turns exactly one specific
transition -- entering PINCH while armed -- into a single click event.

It does not read landmarks, measurements, EMA state, or thresholds, and it
does not influence gesture confirmation in any way. It has no opinion about
how "PINCH" was decided; it only reacts to the label.

State model
-----------
PINCH is a state, not an edge. The click fires on PINCH ENTER only, and
only while armed:

    armed=False (initial) -- must see confirmed OPEN to arm
    OPEN      -> armed = True
    NO HAND   -> armed = False (forces a fresh confirmed OPEN after any
                 hand re-entry -- a hand that leaves frame armed and comes
                 back already pinched must NOT click)
    UNKNOWN   -> no change to armed state (does not arm, does not disarm)
    PINCH     -> if armed: fire one click, then armed = False (must
                 re-arm via a fresh OPEN); otherwise no click

Because armed=False after a click already prevents any further click while
PINCH is held or re-entered, no additional "was the previous frame also
PINCH" check is needed -- armed alone is sufficient.

Because NO HAND explicitly disarms, and UNKNOWN never changes armed:
    OPEN -> NO HAND -> PINCH             = NO click (correct: re-entry)
    OPEN -> NO HAND -> UNKNOWN -> PINCH  = NO click (still disarmed)
    OPEN -> NO HAND -> OPEN -> PINCH     = ONE click (fresh OPEN re-armed)
    OPEN -> UNKNOWN -> PINCH             = ONE click (UNKNOWN never disarmed)

Safety layering
----------------
1. `enabled` is a master kill-switch. When False, the state machine still
   runs (so logging/armed-state stay meaningful), but no real OS click can
   ever be executed.
2. `dry_run` (default True) additionally suppresses the real PyAutoGUI call
   even when enabled -- the click event is still detected and logged.
3. Only one code path ever calls pyautogui: the bottom of `process_gesture`,
   gated by `enabled and not dry_run and cooldown_ok`.
4. A cooldown is a secondary safety net only. The state machine (armed /
   PINCH-entry-only) is what actually prevents repeated clicks while PINCH
   is held; the cooldown exists purely as a backstop against pathological
   rapid state flicker, not as the primary debounce mechanism.
5. There is no shutdown/close path that can trigger a click -- `close()` is
   a no-op provided only for interface symmetry with the other controllers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional
import sys
import time

try:
    import pyautogui

    HAS_PYAUTOGUI = True
except ImportError:
    HAS_PYAUTOGUI = False


CONFIRMED_STATES = ("NO HAND", "UNKNOWN", "OPEN", "PINCH")


@dataclass
class ClickConfig:
    """Configuration for the click interaction layer.

    enabled: master switch. If False, no real click can ever fire,
        regardless of dry_run. Default True so the state machine and its
        logging are active out of the box; flip to False to fully disable.
    dry_run: if True (default), a detected click event is logged but
        PyAutoGUI is never called. Must be explicitly set False to allow
        any real OS click, and only takes effect if enabled is also True.
    cooldown_seconds: secondary debounce only. Minimum wall-clock time
        between two real click executions. 0.0 (default) disables this
        layer entirely, relying solely on the state machine. Kept small
        and explicit rather than used as the primary protection.
    """

    enabled: bool = True
    dry_run: bool = True
    cooldown_seconds: float = 0.0


@dataclass
class ClickResult:
    """Everything needed to log one frame's click-layer decision."""

    confirmed_gesture: str
    armed: bool
    click_triggered: bool  # state machine decided this is a PINCH-enter event
    click_executed: bool  # PyAutoGUI was actually called
    mode: str  # "disabled" / "dry-run" / "real-click"
    suppressed_reason: Optional[str] = None  # why click_executed is False despite click_triggered


class ClickController:
    """Turns confirmed-gesture PINCH-enter events into left-click actions."""

    def __init__(
        self,
        config: Optional[ClickConfig] = None,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or ClickConfig()
        self._time_fn = time_fn

        self._armed: bool = False
        self._previous_gesture: str = "NO HAND"
        self._last_click_time: Optional[float] = None

        if self.config.enabled and not self.config.dry_run and not HAS_PYAUTOGUI:
            print(
                "WARNING: pyautogui not installed; click_controller forced "
                "into dry-run behavior for real-click calls.",
                file=sys.stderr,
            )

    @property
    def armed(self) -> bool:
        return self._armed

    def _mode_label(self) -> str:
        if not self.config.enabled:
            return "disabled"
        if self.config.dry_run:
            return "dry-run"
        return "real-click"

    def process_gesture(self, confirmed_gesture: str) -> ClickResult:
        """Feed one frame's confirmed gesture string; returns the decision.

        confirmed_gesture must be one of CONFIRMED_STATES. Unknown strings
        are treated the same as "UNKNOWN" (no arm/disarm change) rather than
        raising, since this layer must never crash the main probe loop.
        """
        if confirmed_gesture not in CONFIRMED_STATES:
            confirmed_gesture = "UNKNOWN"

        click_triggered = False

        if confirmed_gesture == "OPEN":
            self._armed = True

        elif confirmed_gesture == "NO HAND":
            # Force a fresh confirmed OPEN after any hand re-entry -- a
            # hand that leaves frame armed and comes back already pinched
            # must NOT click.
            self._armed = False

        elif confirmed_gesture == "PINCH":
            if self._armed:
                click_triggered = True
                self._armed = False  # must re-arm via a fresh OPEN

        # "UNKNOWN" intentionally leaves self._armed untouched.

        self._previous_gesture = confirmed_gesture

        click_executed = False
        suppressed_reason: Optional[str] = None

        if click_triggered:
            if not self.config.enabled:
                suppressed_reason = "click layer disabled"
            else:
                now = self._time_fn()
                cooldown_active = (
                    self.config.cooldown_seconds > 0.0
                    and self._last_click_time is not None
                    and (now - self._last_click_time) < self.config.cooldown_seconds
                )
                if cooldown_active:
                    suppressed_reason = "cooldown active"
                elif self.config.dry_run:
                    self._last_click_time = now
                    suppressed_reason = "dry-run mode"
                else:
                    self._last_click_time = now
                    if HAS_PYAUTOGUI:
                        pyautogui.click()
                        click_executed = True
                    else:
                        suppressed_reason = "pyautogui not installed"

        return ClickResult(
            confirmed_gesture=confirmed_gesture,
            armed=self._armed,
            click_triggered=click_triggered,
            click_executed=click_executed,
            mode=self._mode_label(),
            suppressed_reason=suppressed_reason,
        )

    def close(self) -> None:
        """No resources to release. Provided for interface symmetry with
        the other controllers. Never triggers a click under any condition."""
        return None

if __name__ == "__main__":
    controller = ClickController(
        ClickConfig(
            enabled=True,
            dry_run=True,  # Safe: does NOT move/click the mouse
        )
    )

    test_sequence = [
        "NO HAND",
        "OPEN",
        "OPEN",
        "PINCH",
        "PINCH",
        "UNKNOWN",
        "PINCH",
        "NO HAND",
        "PINCH",
        "OPEN",
        "PINCH",
    ]

    print("ClickController test")
    print("-" * 60)

    for gesture in test_sequence:
        result = controller.process_gesture(gesture)

        print(
            f"gesture={result.confirmed_gesture:8s} | "
            f"armed={str(result.armed):5s} | "
            f"triggered={str(result.click_triggered):5s} | "
            f"executed={str(result.click_executed):5s} | "
            f"mode={result.mode:10s} | "
            f"reason={result.suppressed_reason}"
        )

    controller.close()