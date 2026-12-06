"""Master ACTIVE/PAUSED interaction state.

This module owns only the FIST-edge pause/resume state machine. It has no
camera, landmark, gesture-classification, or desktop-controller dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InteractionUpdate:
    """State and transition information for one confirmed-gesture frame."""

    state: str
    actions_allowed: bool
    entered_paused: bool = False
    entered_active: bool = False


class InteractionManager:
    """Toggle master interaction state on confirmed FIST rising edges."""

    ACTIVE = "ACTIVE"
    PAUSED = "PAUSED"

    def __init__(self) -> None:
        self._state = self.ACTIVE
        self._fist_confirmed_prev = False

    @property
    def state(self) -> str:
        """Current master interaction state."""
        return self._state

    @property
    def actions_allowed(self) -> bool:
        """Whether desktop actions may run on the current frame."""
        return self._state == self.ACTIVE

    def update(self, confirmed_gesture: str) -> InteractionUpdate:
        """Consume one confirmed gesture and report any state transition.

        A transition occurs only when confirmed_gesture becomes ``"FIST"``
        after a non-FIST value. Any non-FIST value, including UNKNOWN and
        NO HAND, rearms the next FIST edge, matching the previous run loop.
        """
        fist_confirmed_now = confirmed_gesture == "FIST"
        entered_paused = False
        entered_active = False

        if fist_confirmed_now and not self._fist_confirmed_prev:
            if self._state == self.ACTIVE:
                self._state = self.PAUSED
                entered_paused = True
            else:
                self._state = self.ACTIVE
                entered_active = True

        self._fist_confirmed_prev = fist_confirmed_now

        return InteractionUpdate(
            state=self._state,
            actions_allowed=self.actions_allowed,
            entered_paused=entered_paused,
            entered_active=entered_active,
        )

    def reset(self) -> None:
        """Restore the initial ACTIVE state and clear FIST edge history."""
        self._state = self.ACTIVE
        self._fist_confirmed_prev = False
