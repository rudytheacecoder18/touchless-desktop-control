"""Draw landmark overlays and measurement text for the CV experiment."""

from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np

from measurements import FrameMeasurements


def draw_landmarks(frame: np.ndarray, landmarks) -> None:
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles
    mp_drawing.draw_landmarks(
        frame,
        landmarks,
        mp.solutions.hands.HAND_CONNECTIONS,
        mp_styles.get_default_hand_landmarks_style(),
        mp_styles.get_default_hand_connections_style(),
    )


def _format_float(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def draw_measurement_panel(
    frame: np.ndarray,
    fps: float,
    measurements: FrameMeasurements | None,
    hand_detected: bool,
    multiple_hands_detected: bool,
) -> None:
    lines: list[str] = [
        f"FPS: {fps:.1f}",
        "Press Q or ESC to quit",
        "",
    ]

    if not hand_detected:
        lines.append("Hand: NOT DETECTED")
        lines.append("Show one hand to the webcam.")
    else:
        if multiple_hands_detected:
            lines.append("Hand: DETECTED (largest hand selected)")
        else:
            lines.append("Hand: DETECTED")

        if measurements and measurements.index_tip and measurements.thumb_tip:
            idx = measurements.index_tip
            th = measurements.thumb_tip
            lines.extend(
                [
                    "",
                    "Index fingertip (landmark 8):",
                    f"  norm X,Y,Z: {_format_float(idx.norm_x)}, {_format_float(idx.norm_y)}, {_format_float(idx.norm_z)}",
                    f"  pixel X,Y:  {idx.pixel_x}, {idx.pixel_y}",
                    "  Z note: MediaPipe relative depth (not cm)",
                    "",
                    "Thumb fingertip (landmark 4):",
                    f"  norm X,Y,Z: {_format_float(th.norm_x)}, {_format_float(th.norm_y)}, {_format_float(th.norm_z)}",
                    f"  pixel X,Y:  {th.pixel_x}, {th.pixel_y}",
                    "  Z note: MediaPipe relative depth (not cm)",
                    "",
                    "Thumb-index distance:",
                    f"  normalized 3D: {_format_float(measurements.thumb_index_distance_norm)}",
                    f"  pixel 2D:      {_format_float(measurements.thumb_index_distance_px, 1)} px",
                    "",
                    "Index movement (frame-to-frame, raw):",
                ]
            )

            if measurements.index_delta_norm:
                dx, dy, dz = measurements.index_delta_norm
                dpx, dpy = measurements.index_delta_px or (0.0, 0.0)
                lines.extend(
                    [
                        f"  delta norm X,Y,Z: {_format_float(dx)}, {_format_float(dy)}, {_format_float(dz)}",
                        f"  delta pixel X,Y:  {_format_float(dpx, 1)}, {_format_float(dpy, 1)}",
                    ]
                )
            else:
                lines.append("  delta: waiting for next frame")

            lines.append("")
            lines.append("Finger extended (provisional rule):")
            for finger in ("index", "middle", "ring", "pinky", "thumb"):
                state = measurements.finger_extended.get(finger)
                label = "yes" if state else "no"
                lines.append(f"  {finger}: {label}")

    y = 24
    for line in lines:
        cv2.putText(
            frame,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        y += 18
