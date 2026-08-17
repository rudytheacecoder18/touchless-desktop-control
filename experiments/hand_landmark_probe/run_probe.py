"""Live webcam probe for MediaPipe hand-landmark measurements."""

from __future__ import annotations

import sys
import time

import cv2
import mediapipe as mp

from display import draw_landmarks, draw_measurement_panel
from hand_selection import select_primary_hand
from measurements import FrameMeasurements, LandmarkPoint, compute_measurements


WINDOW_NAME = "Hand Landmark Probe"
CAMERA_INDEX = 0
QUIT_KEYS = {ord("q"), ord("Q"), 27}


def _create_hands_tracker():
    try:
        return mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    except Exception as exc:  # pragma: no cover - runtime dependency guard
        raise RuntimeError(f"MediaPipe Hands initialization failed: {exc}") from exc


def _open_webcam():
    capture = cv2.VideoCapture(CAMERA_INDEX)
    if not capture.isOpened():
        raise RuntimeError(
            f"Webcam unavailable: could not open camera index {CAMERA_INDEX}."
        )
    return capture


def _landmark_point_from_measurements(
    measurements: FrameMeasurements | None,
) -> LandmarkPoint | None:
    if measurements is None or measurements.index_tip is None:
        return None
    return measurements.index_tip


def run() -> int:
    capture = None
    hands = None

    try:
        hands = _create_hands_tracker()
        capture = _open_webcam()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    previous_index_tip: LandmarkPoint | None = None
    frame_count = 0
    fps = 0.0
    fps_timer = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                print("ERROR: Failed to read frame from webcam.", file=sys.stderr)
                return 1

            frame = cv2.flip(frame, 1)
            frame_height, frame_width = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = hands.process(rgb_frame)

            hand_landmarks_list = results.multi_hand_landmarks or []
            multiple_hands = len(hand_landmarks_list) > 1
            primary_landmarks = select_primary_hand(hand_landmarks_list)

            measurements: FrameMeasurements | None = None
            if primary_landmarks is not None:
                draw_landmarks(frame, primary_landmarks)
                measurements = compute_measurements(
                    primary_landmarks.landmark,
                    frame_width,
                    frame_height,
                    previous_index_tip=previous_index_tip,
                )
                previous_index_tip = _landmark_point_from_measurements(measurements)
            else:
                previous_index_tip = None

            frame_count += 1
            elapsed = time.perf_counter() - fps_timer
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                fps_timer = time.perf_counter()

            draw_measurement_panel(
                frame,
                fps=fps,
                measurements=measurements,
                hand_detected=primary_landmarks is not None,
                multiple_hands_detected=multiple_hands,
            )

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in QUIT_KEYS:
                break

    finally:
        if capture is not None:
            capture.release()
        if hands is not None:
            hands.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
