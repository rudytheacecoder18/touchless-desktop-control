"""Select the primary hand when multiple hands are detected."""

from __future__ import annotations

from typing import Any


def _hand_bbox_area(landmarks: list[Any]) -> float:
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def select_primary_hand(multi_hand_landmarks: list[list[Any]]) -> list[Any] | None:
    """Return landmarks for the largest detected hand by normalized bounding-box area."""
    if not multi_hand_landmarks:
        return None

    return max(multi_hand_landmarks, key=_hand_bbox_area)
