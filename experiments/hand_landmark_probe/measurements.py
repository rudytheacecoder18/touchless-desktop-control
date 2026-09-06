"""Compute provisional landmark measurements for the CV experiment."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from landmarks import (
    FINGER_NAMES,
    FINGER_TIP_PIP,
    INDEX_FINGER_TIP,
    INDEX_MCP,
    MIDDLE_FINGER_TIP,
    PINKY_TIP,
    RING_FINGER_TIP,
    THUMB_IP,
    THUMB_TIP,
    WRIST,
)


@dataclass
class LandmarkPoint:
    norm_x: float
    norm_y: float
    norm_z: float
    pixel_x: int
    pixel_y: int


@dataclass
class FrameMeasurements:
    index_tip: LandmarkPoint | None = None
    thumb_tip: LandmarkPoint | None = None
    thumb_index_distance_norm: float | None = None
    thumb_index_distance_px: float | None = None
    hand_size_px: float | None = None
    hand_relative_pinch_ratio: float | None = None
    ring_pinky_distance_px: float | None = None
    hand_relative_ring_pinky_ratio: float | None = None
    index_delta_norm: tuple[float, float, float] | None = None
    index_delta_px: tuple[float, float] | None = None
    finger_extended: dict[str, bool] = field(default_factory=dict)


def _to_point(landmark: Any, frame_width: int, frame_height: int) -> LandmarkPoint:
    return LandmarkPoint(
        norm_x=landmark.x,
        norm_y=landmark.y,
        norm_z=landmark.z,
        pixel_x=int(landmark.x * frame_width),
        pixel_y=int(landmark.y * frame_height),
    )


def _distance_3d(a: LandmarkPoint, b: LandmarkPoint) -> float:
    return math.sqrt(
        (a.norm_x - b.norm_x) ** 2
        + (a.norm_y - b.norm_y) ** 2
        + (a.norm_z - b.norm_z) ** 2
    )


def _distance_2d_px(a: LandmarkPoint, b: LandmarkPoint) -> float:
    return math.hypot(a.pixel_x - b.pixel_x, a.pixel_y - b.pixel_y)


def _landmark_distance_to_wrist(landmarks: list[Any], index: int) -> float:
    wrist = landmarks[WRIST]
    point = landmarks[index]
    return math.sqrt(
        (point.x - wrist.x) ** 2
        + (point.y - wrist.y) ** 2
        + (point.z - wrist.z) ** 2
    )


def _finger_extended(landmarks: list[Any], tip_index: int, pip_index: int) -> bool:
    """Provisional rule: extended if tip is farther from wrist than PIP is."""
    tip_dist = _landmark_distance_to_wrist(landmarks, tip_index)
    pip_dist = _landmark_distance_to_wrist(landmarks, pip_index)
    return tip_dist > pip_dist


def _thumb_extended(landmarks: list[Any]) -> bool:
    """Provisional thumb rule using tip vs IP distance to wrist."""
    tip_dist = _landmark_distance_to_wrist(landmarks, THUMB_TIP)
    ip_dist = _landmark_distance_to_wrist(landmarks, THUMB_IP)
    return tip_dist > ip_dist


def compute_measurements(
    landmarks: list[Any],
    frame_width: int,
    frame_height: int,
    previous_index_tip: LandmarkPoint | None = None,
) -> FrameMeasurements:
    index_tip = _to_point(landmarks[INDEX_FINGER_TIP], frame_width, frame_height)
    thumb_tip = _to_point(landmarks[THUMB_TIP], frame_width, frame_height)
    wrist = _to_point(landmarks[WRIST], frame_width, frame_height)
    index_mcp = _to_point(landmarks[INDEX_MCP], frame_width, frame_height)
    ring_tip = _to_point(landmarks[RING_FINGER_TIP], frame_width, frame_height)
    pinky_tip = _to_point(landmarks[PINKY_TIP], frame_width, frame_height)

    hand_size_px = _distance_2d_px(wrist, index_mcp)
    thumb_index_px = _distance_2d_px(index_tip, thumb_tip)
    ring_pinky_px = _distance_2d_px(ring_tip, pinky_tip)

    hand_relative_pinch_ratio = (
        thumb_index_px / hand_size_px if hand_size_px > 0 else None
    )
    hand_relative_ring_pinky_ratio = (
        ring_pinky_px / hand_size_px if hand_size_px > 0 else None
    )

    measurements = FrameMeasurements(
        index_tip=index_tip,
        thumb_tip=thumb_tip,
        thumb_index_distance_norm=_distance_3d(index_tip, thumb_tip),
        thumb_index_distance_px=thumb_index_px,
        hand_size_px=hand_size_px,
        hand_relative_pinch_ratio=hand_relative_pinch_ratio,
        ring_pinky_distance_px=ring_pinky_px,
        hand_relative_ring_pinky_ratio=hand_relative_ring_pinky_ratio,
    )

    if previous_index_tip is not None:
        measurements.index_delta_norm = (
            index_tip.norm_x - previous_index_tip.norm_x,
            index_tip.norm_y - previous_index_tip.norm_y,
            index_tip.norm_z - previous_index_tip.norm_z,
        )
        measurements.index_delta_px = (
            float(index_tip.pixel_x - previous_index_tip.pixel_x),
            float(index_tip.pixel_y - previous_index_tip.pixel_y),
        )

    for name, (tip_idx, pip_idx) in zip(FINGER_NAMES, FINGER_TIP_PIP):
        measurements.finger_extended[name] = _finger_extended(landmarks, tip_idx, pip_idx)

    measurements.finger_extended["thumb"] = _thumb_extended(landmarks)
    return measurements