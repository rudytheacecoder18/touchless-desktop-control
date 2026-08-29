"""Minimal test runner with diagnostic latency instrumentation for cursor responsiveness."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp

# Add project directories to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROBE_DIR = PROJECT_ROOT / "experiments" / "hand_landmark_probe"
CONTROLS_DIR = PROJECT_ROOT / "src" / "controls"

for path in (PROJECT_ROOT, PROBE_DIR, CONTROLS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from display import draw_landmarks, draw_measurement_panel
from hand_selection import select_primary_hand
from measurements import FrameMeasurements, LandmarkPoint, compute_measurements
from src.controls.cursor_controller import CursorController, CursorMappingConfig

WINDOW_NAME = "Touchless Desktop Control - Index Cursor Test"
CAMERA_INDEX = 0
QUIT_KEYS = {ord("q"), ord("Q"), 27}
TOGGLE_CURSOR_KEY = ord("m")
TOGGLE_CURSOR_KEY_UPPER = ord("M")
CALIBRATE_KEY = ord("c")
CALIBRATE_KEY_UPPER = ord("C")
RESET_KEY = ord("r")
RESET_KEY_UPPER = ord("R")
CAPTURE_KEY = 32  # Spacebar

MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"


class LatencyDiagnostics:
    """Non-intrusive diagnostic tracker for pipeline latency breakdown."""

    def __init__(self, window_size: int = 30) -> None:
        self.window_size = window_size
        self.t_last_loop_start: Optional[float] = None

        self.dt_ms_hist: list[float] = []
        self.read_ms_hist: list[float] = []
        self.mp_ms_hist: list[float] = []
        self.cursor_ms_hist: list[float] = []
        self.total_ms_hist: list[float] = []

        self.cursor_calls_sec: int = 0
        self.cursor_hz: float = 0.0
        self.hz_timer: float = time.perf_counter()

    def record_frame(
        self,
        t_start: float,
        t_read_done: float,
        t_mp_done: float,
        t_cursor_start: float,
        t_cursor_done: float,
        t_loop_end: float,
        cursor_updated: bool,
    ) -> None:
        now = time.perf_counter()
        dt_ms = (t_start - self.t_last_loop_start) * 1000.0 if self.t_last_loop_start else 0.0
        self.t_last_loop_start = t_start

        read_ms = (t_read_done - t_start) * 1000.0
        mp_ms = (t_mp_done - t_read_done) * 1000.0
        cursor_ms = (t_cursor_done - t_cursor_start) * 1000.0 if cursor_updated else 0.0
        total_ms = (t_loop_end - t_start) * 1000.0

        if dt_ms > 0:
            self.dt_ms_hist.append(dt_ms)
        self.read_ms_hist.append(read_ms)
        self.mp_ms_hist.append(mp_ms)
        if cursor_updated:
            self.cursor_ms_hist.append(cursor_ms)
        self.total_ms_hist.append(total_ms)

        if len(self.dt_ms_hist) > self.window_size:
            self.dt_ms_hist.pop(0)
        if len(self.read_ms_hist) > self.window_size:
            self.read_ms_hist.pop(0)
        if len(self.mp_ms_hist) > self.window_size:
            self.mp_ms_hist.pop(0)
        if len(self.cursor_ms_hist) > self.window_size:
            self.cursor_ms_hist.pop(0)
        if len(self.total_ms_hist) > self.window_size:
            self.total_ms_hist.pop(0)

        if cursor_updated:
            self.cursor_calls_sec += 1

        if now - self.hz_timer >= 1.0:
            self.cursor_hz = self.cursor_calls_sec / (now - self.hz_timer)
            self.cursor_calls_sec = 0
            self.hz_timer = now

    def summary(self) -> Dict[str, float]:
        if not self.dt_ms_hist:
            return {
                "fps": 0.0,
                "dt_ms": 0.0,
                "read_ms": 0.0,
                "mp_ms": 0.0,
                "cursor_ms": 0.0,
                "total_ms": 0.0,
                "cursor_hz": 0.0,
            }

        avg_dt = float(np.mean(self.dt_ms_hist))
        fps = 1000.0 / avg_dt if avg_dt > 0 else 0.0
        avg_cursor_ms = float(np.mean(self.cursor_ms_hist)) if self.cursor_ms_hist else 0.0

        return {
            "fps": round(fps, 1),
            "dt_ms": round(avg_dt, 2),
            "read_ms": round(float(np.mean(self.read_ms_hist)), 2),
            "mp_ms": round(float(np.mean(self.mp_ms_hist)), 2),
            "cursor_ms": round(avg_cursor_ms, 2),
            "total_ms": round(float(np.mean(self.total_ms_hist)), 2),
            "cursor_hz": round(self.cursor_hz, 1),
        }


def _create_hand_landmarker():
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Hand Landmarker model not found: {MODEL_PATH}")

    base_options = mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def run() -> int:
    try:
        landmarker = _create_hand_landmarker()
        capture = cv2.VideoCapture(CAMERA_INDEX)
        if not capture.isOpened():
            raise RuntimeError(f"Webcam unavailable at camera index {CAMERA_INDEX}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    cursor_config = CursorMappingConfig(
        cam_min_x=0.15, cam_max_x=0.85, cam_min_y=0.15, cam_max_y=0.85
    )
    cursor_ctrl = CursorController(config=cursor_config, enabled=False)
    diagnostics = LatencyDiagnostics()

    previous_index_tip: LandmarkPoint | None = None
    start_time = time.perf_counter()
    last_timestamp_ms = -1
    is_capturing_trigger = False

    print("=== Index-Fingertip Cursor Diagnostic Test (With Latency Profiler) ===")
    print("Controls:")
    print("  M       : Toggle OS cursor control ON / OFF (Default: OFF)")
    print("  C       : Start Diagnostic Calibration Workflow")
    print("  SPACE   : Capture 15-frame averaged sample for active target")
    print("  R       : Reset calibration back to active-region mapping")
    print("  Q / ESC : Safe Exit")

    try:
        while True:
            t_loop_start = time.perf_counter()

            ok, frame = capture.read()
            t_read_done = time.perf_counter()

            if not ok or frame is None:
                print("ERROR: Failed to read webcam frame.", file=sys.stderr)
                break

            frame = cv2.flip(frame, 1)
            frame_height, frame_width = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            now_ms = int((time.perf_counter() - start_time) * 1000)
            timestamp_ms = max(now_ms, last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms

            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            t_mp_done = time.perf_counter()

            hand_landmarks_list = result.hand_landmarks or []
            primary_landmarks = select_primary_hand(hand_landmarks_list)

            measurements: FrameMeasurements | None = None
            if primary_landmarks is not None:
                draw_landmarks(frame, primary_landmarks)
                measurements = compute_measurements(
                    primary_landmarks,
                    frame_width,
                    frame_height,
                    previous_index_tip=previous_index_tip,
                )
                previous_index_tip = measurements.index_tip if measurements else None
            else:
                previous_index_tip = None

            # Render active camera region box
            rect_x1 = int(cursor_config.cam_min_x * frame_width)
            rect_y1 = int(cursor_config.cam_min_y * frame_height)
            rect_x2 = int(cursor_config.cam_max_x * frame_width)
            rect_y2 = int(cursor_config.cam_max_y * frame_height)
            cv2.rectangle(frame, (rect_x1, rect_y1), (rect_x2, rect_y2), (255, 255, 0), 1)

            t_cursor_start = time.perf_counter()
            cursor_updated = False

            if primary_landmarks and measurements and measurements.index_tip:
                idx = measurements.index_tip
                mapped_pos = cursor_ctrl.update_cursor(idx.norm_x, idx.norm_y)
                cursor_updated = cursor_ctrl.enabled

                if is_capturing_trigger:
                    step_status = cursor_ctrl.calibrator.process_frame_sample(
                        idx.norm_x, idx.norm_y, capturing=True
                    )
                    if step_status and step_status.get("type") in (
                        "CALIB_STEP_COMPLETE",
                        "VAL_STEP_COMPLETE",
                        "ERROR",
                    ):
                        is_capturing_trigger = False
            else:
                cursor_ctrl.update_cursor(None, None)
                mapped_pos = None

            t_cursor_done = time.perf_counter()

            draw_measurement_panel(
                frame,
                fps=diagnostics.summary()["fps"],
                measurements=measurements,
                hand_detected=primary_landmarks is not None,
                multiple_hands_detected=len(hand_landmarks_list) > 1,
            )

            # Overlay Latency Diagnostics Box
            stats = diagnostics.summary()
            diag_text = (
                f"FPS: {stats['fps']} | Frame dt: {stats['dt_ms']}ms | "
                f"Read: {stats['read_ms']}ms | MP: {stats['mp_ms']}ms | "
                f"Cursor API: {stats['cursor_ms']}ms | Cursor Hz: {stats['cursor_hz']}"
            )
            cv2.putText(
                frame,
                diag_text,
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
            )

            calib = cursor_ctrl.calibrator
            if calib.state in ("CALIBRATING", "VALIDATING"):
                target_info = calib.current_target_info
                if target_info:
                    label, pt = target_info
                    phase_str = (
                        f"CALIB [{calib.step_index + 1}/5]"
                        if calib.state == "CALIBRATING"
                        else f"VALIDATION [{calib.step_index + 1}/4]"
                    )
                    status_str = (
                        "SAMPLING..."
                        if is_capturing_trigger
                        else "READY: Point finger & press SPACE"
                    )
                    prompt_text = f"{phase_str} Target '{label}' {pt} | {status_str}"
                    cv2.putText(
                        frame,
                        prompt_text,
                        (12, frame_height - 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 255),
                        2,
                    )

            mode_label = "AFFINE FIT" if calib.is_calibrated else "DEFAULT REGION"
            cursor_status_text = (
                f"CURSOR CONTROL: {'ENABLED [M]' if cursor_ctrl.enabled else 'DISABLED [M]'} "
                f"({mode_label})"
            )
            status_color = (0, 255, 0) if cursor_ctrl.enabled else (0, 0, 255)
            cv2.putText(
                frame,
                cursor_status_text,
                (12, frame_height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                status_color,
                2,
            )

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            t_loop_end = time.perf_counter()

            diagnostics.record_frame(
                t_loop_start,
                t_read_done,
                t_mp_done,
                t_cursor_start,
                t_cursor_done,
                t_loop_end,
                cursor_updated,
            )

            if key in QUIT_KEYS:
                break
            elif key in (TOGGLE_CURSOR_KEY, TOGGLE_CURSOR_KEY_UPPER):
                is_on = cursor_ctrl.toggle_enabled()
                print(f"[INFO] Cursor control {'ENABLED' if is_on else 'DISABLED'}")
            elif key in (CALIBRATE_KEY, CALIBRATE_KEY_UPPER):
                calib.start_calibration()
                is_capturing_trigger = False
            elif key in (RESET_KEY, RESET_KEY_UPPER):
                calib.reset()
                is_capturing_trigger = False
            elif key == CAPTURE_KEY and calib.state in ("CALIBRATING", "VALIDATING"):
                if measurements and measurements.index_tip:
                    is_capturing_trigger = True
                    calib.trigger_sample_capture()

    finally:
        capture.release()
        landmarker.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(run())