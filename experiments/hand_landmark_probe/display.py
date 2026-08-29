"""Draw landmark overlays and measurement panels for hand tracking experiments."""

from __future__ import annotations

from typing import Any
import cv2
import mediapipe as mp
import numpy as np


def draw_landmarks(frame: np.ndarray, landmarks: Any) -> None:
    """Render MediaPipe hand landmarks and connection lines on the frame."""
    mp_drawing = mp.tasks.vision.drawing_utils
    mp_drawing_styles = mp.tasks.vision.drawing_styles
    hand_connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

    mp_drawing.draw_landmarks(
        frame,
        landmarks,
        hand_connections,
        mp_drawing_styles.get_default_hand_landmarks_style(),
        mp_drawing_styles.get_default_hand_connections_style(),
    )


def draw_measurement_panel(
    frame: np.ndarray,
    fps: float,
    measurements: Any | None,
    hand_detected: bool,
    multiple_hands_detected: bool,
    recording_status: Any | None = None,
) -> None:
    """Render cursor-test measurement information overlay on the frame."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (430, 190), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    lines = [
        f"FPS: {fps:.1f}",
        f"Hand: {'DETECTED' if hand_detected else 'NO HAND'}",
        f"Multiple hands: {'YES' if multiple_hands_detected else 'NO'}",
    ]

    if measurements is not None and getattr(measurements, "index_tip", None) is not None:
        idx = measurements.index_tip
        lines.append(f"Index Norm: ({idx.norm_x:.3f}, {idx.norm_y:.3f})")
        lines.append(f"Index Pixel: ({idx.pixel_x}, {idx.pixel_y})")
    else:
        lines.append("Index Norm: n/a")
        lines.append("Index Pixel: n/a")

    y = 35
    for text in lines:
        cv2.putText(
            frame,
            text,
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y += 28


def draw_signal_probe_panel(
    frame: np.ndarray,
    fps: float,
    hand_detected: bool,
    raw_ratio: float | None,
    smoothed_ratio: float | None,
    hand_size_px: float | None,
    candidate_gesture: str,
    confirmed_gesture: str,
    recording_status: Any | None = None,
) -> None:
    """Render signal probe status panel for run_probe.py compatibility."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (350, 150), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    lines = [
        f"Signal Probe FPS: {fps:.1f}",
        f"Hand Status: {'TRACKING' if hand_detected else 'SEARCHING'}",
        f"Raw Ratio: {raw_ratio:.3f}" if raw_ratio is not None else "Raw Ratio: n/a",
        f"Smoothed Ratio: {smoothed_ratio:.3f}" if smoothed_ratio is not None else "Smoothed Ratio: n/a",
        f"Hand Size (px): {hand_size_px:.1f}" if hand_size_px is not None else "Hand Size (px): n/a",
        f"Candidate: {candidate_gesture}",
        f"Confirmed: {confirmed_gesture}",
    ]

    y = 35
    for text in lines:
        cv2.putText(
            frame,
            text,
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y += 25