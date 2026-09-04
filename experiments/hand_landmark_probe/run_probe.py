"""Live webcam signal-processing visualization and measurement recording probe."""

from __future__ import annotations
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import mediapipe as mp

from display import draw_landmarks, draw_signal_probe_panel
from hand_selection import select_primary_hand
from measurements import FrameMeasurements, LandmarkPoint, compute_measurements
from recording import LABELS, MeasurementRecorder
from src.controls.click_controller import ClickController, ClickConfig
from src.controls.scroll_controller import ScrollController, ScrollConfig
from src.controls.cursor_controller import CursorController
from src.controls.volume_controller import VolumeController, VolumeConfig

WINDOW_NAME = "Signal Processing & Measurement Probe"
CAMERA_INDEX = 0
QUIT_KEYS = {ord("q"), ord("Q"), 27}
RECORD_TOGGLE_KEYS = {ord("r"), ord("R")}
RESET_KEYS = {ord("c"), ord("C")}
CURSOR_TOGGLE_KEYS = {ord("m"), ord("M")}
LABEL_KEYS = {ord(k) for k in LABELS}

MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
DATA_DIR = PROJECT_ROOT / "data" / "measurements"

# --- Signal Processing Parameters ---
EMA_ALPHA = 0.30
PINCH_THRESHOLD = 0.45
OPEN_THRESHOLD = 0.65
MIN_HAND_SIZE_PX = 30.0
CONFIRMATION_FRAMES = 6
UNKNOWN_GRACE_FRAMES = 5
SAFEGUARD_ENABLED = True


class LiveSignalProcessor:
    """Maintains frame-to-frame signal smoothing and gesture state filtering."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.smoothed_ratio: float | None = None
        self.candidate_gesture: str = "NO HAND"
        self.confirmed_gesture: str = "NO HAND"
        self.pending_candidate: str | None = None
        self.candidate_frame_count: int = 0
        self.grace_counter: int = 0
        self.tracking_loss_counter: int = 0

    def process_frame(
        self, hand_detected: bool, measurements: FrameMeasurements | None
    ) -> tuple[float | None, float | None, float | None, str, str]:
        if (
            not hand_detected
            or measurements is None
            or measurements.hand_size_px is None
            or measurements.hand_relative_pinch_ratio is None
        ):
            self.tracking_loss_counter += 1
            if self.tracking_loss_counter > UNKNOWN_GRACE_FRAMES:
                self.reset()
                return None, None, None, "NO HAND", "NO HAND"
            return None, self.smoothed_ratio, None, "UNKNOWN", self.confirmed_gesture

        self.tracking_loss_counter = 0
        hand_size = measurements.hand_size_px
        raw_ratio = measurements.hand_relative_pinch_ratio

        candidate = "UNKNOWN"
        if hand_size >= MIN_HAND_SIZE_PX:
            # FIST is checked before the PINCH/OPEN ratio classification so a
            # closed fist (which can also produce a low pinch ratio) cannot
            # be accidentally classified as PINCH. This reuses the existing
            # finger_extended measurements already computed for the OPEN
            # safeguard below -- no new landmark math. Thumb is intentionally
            # excluded for now per the minimal first-slice scope.
            is_fist = not any(
                measurements.finger_extended.get(name, True)
                for name in ("index", "middle", "ring", "pinky")
            )

            if is_fist:
                candidate = "FIST"
            else:
                if self.smoothed_ratio is None:
                    self.smoothed_ratio = raw_ratio
                else:
                    self.smoothed_ratio = (
                        EMA_ALPHA * raw_ratio + (1.0 - EMA_ALPHA) * self.smoothed_ratio
                    )

                if self.smoothed_ratio <= PINCH_THRESHOLD:
                    candidate = "PINCH"
                elif self.smoothed_ratio >= OPEN_THRESHOLD:
                    if SAFEGUARD_ENABLED:
                        if measurements.finger_extended.get("index", True):
                            candidate = "OPEN"
                        else:
                            candidate = "UNKNOWN"
                    else:
                        candidate = "OPEN"
        else:
            candidate = "UNKNOWN"

        self.candidate_gesture = candidate

        # Temporal Confirmation & Grace Frames State Machine
        if candidate in ("OPEN", "PINCH", "FIST"):
            if candidate == self.pending_candidate:
                self.candidate_frame_count += 1
            else:
                self.pending_candidate = candidate
                self.candidate_frame_count = 1

            if self.candidate_frame_count >= CONFIRMATION_FRAMES:
                self.confirmed_gesture = candidate
                self.grace_counter = 0

        elif candidate == "UNKNOWN":
            self.pending_candidate = "UNKNOWN"
            self.candidate_frame_count = 0

            if self.confirmed_gesture in ("OPEN", "PINCH"):
                self.grace_counter += 1
                if self.grace_counter > UNKNOWN_GRACE_FRAMES:
                    self.confirmed_gesture = "UNKNOWN"
            else:
                self.confirmed_gesture = "UNKNOWN"
                self.grace_counter = 0

        return (
            raw_ratio,
            self.smoothed_ratio,
            hand_size,
            self.candidate_gesture,
            self.confirmed_gesture,
        )


def compute_orientation_ry(primary_landmarks) -> float | None:
    """Calculate normalized vertical ratio Ry from index and middle finger landmarks.

    Landmarks used:
    - 5:  Index MCP
    - 8:  Index Tip
    - 9:  Middle MCP
    - 12: Middle Tip
    """
    if primary_landmarks is None or len(primary_landmarks) <= 12:
        return None

    lm5 = primary_landmarks[5]
    lm8 = primary_landmarks[8]
    lm9 = primary_landmarks[9]
    lm12 = primary_landmarks[12]

    mcp_mid_x = (lm5.x + lm9.x) / 2.0
    mcp_mid_y = (lm5.y + lm9.y) / 2.0
    tip_mid_x = (lm8.x + lm12.x) / 2.0
    tip_mid_y = (lm8.y + lm12.y) / 2.0

    vx = tip_mid_x - mcp_mid_x
    vy = tip_mid_y - mcp_mid_y
    norm = math.hypot(vx, vy)

    if norm < 1e-6:
        return 0.0

    return vy / norm


def _create_hand_landmarker():
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Hand Landmarker model not found: {MODEL_PATH}")

    base_options = mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def run() -> int:
    capture = None
    landmarker = None

    try:
        landmarker = _create_hand_landmarker()
        capture = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if not capture.isOpened():
            raise RuntimeError(
                f"Webcam unavailable: camera index {CAMERA_INDEX}."
            )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    processor = LiveSignalProcessor()
    recorder = MeasurementRecorder(DATA_DIR)

    click_controller = ClickController(
        config=ClickConfig(
            enabled=True,
            dry_run=False,
        )
    )

    scroll_controller = ScrollController(
        ScrollConfig(
            enabled=True,
            dry_run=False,
        )
    )

    # Cursor is deliberately OFF at startup. Press M to enable/disable it.
    cursor_controller = CursorController(enabled=False)

    volume_controller = VolumeController(
        config=VolumeConfig(
            enabled=True,
            dry_run=False,
        )
    )

    # No MasterInteractionState/Pause mechanism exists in the working tree
    # yet. This flag is the single integration point Pause will set once
    # that slice lands -- VolumeController itself has no pause logic of
    # its own (see VolumeController.process's `active` argument).
    paused = False

    previous_index_tip: LandmarkPoint | None = None
    frame_count = 0
    fps = 0.0
    fps_timer = time.perf_counter()
    timestamp_ms = 0
    frame_index = 0
    previous_interaction_state = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                print("ERROR: Failed to read frame.", file=sys.stderr)
                return 1

            frame = cv2.flip(frame, 1)
            frame_height, frame_width = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=rgb_frame
            )

            timestamp_ms += 1
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            hand_landmarks_list = result.hand_landmarks or []
            primary_landmarks = select_primary_hand(hand_landmarks_list)

            selected_hand_index: int | None = None
            if primary_landmarks is not None:
                for i, candidate in enumerate(hand_landmarks_list):
                    if candidate is primary_landmarks:
                        selected_hand_index = i
                        break

            measurements: FrameMeasurements | None = None
            two_finger_active = False
            ry: float | None = None

            if primary_landmarks is not None:
                draw_landmarks(frame, primary_landmarks)
                measurements = compute_measurements(
                    primary_landmarks,
                    frame_width,
                    frame_height,
                    previous_index_tip=previous_index_tip,
                )

                previous_index_tip = measurements.index_tip

                two_finger_active = (
                    measurements.finger_extended.get("index", False)
                    and measurements.finger_extended.get("middle", False)
                )

                if two_finger_active:
                    ry = compute_orientation_ry(primary_landmarks)

                # Cursor movement is suppressed during two-finger scrolling so
                # the cursor and scroll interaction do not fight each other.
                if not two_finger_active and measurements.index_tip is not None:
                    cursor_controller.update_cursor(
                        measurements.index_tip.norm_x,
                        measurements.index_tip.norm_y,
                    )

                scroll_result = scroll_controller.process(
                    two_finger_active=two_finger_active,
                    ry=ry,
                    tracking_lost=False,
                )

                if two_finger_active and previous_interaction_state != "TWO_FINGER_SCROLL":
                    print("[STATE] TWO_FINGER_SCROLL")
                    previous_interaction_state = "TWO_FINGER_SCROLL"

                if scroll_result.scroll_amount != 0:
                    direction = "UP" if scroll_result.scroll_amount > 0 else "DOWN"
                    print(
                        "[SCROLL] "
                        f"direction={direction} "
                        f"amount={abs(scroll_result.scroll_amount)} "
                        f"ry={scroll_result.delta_y:.4f} "
                        f"executed={scroll_result.executed} "
                        f"mode={scroll_result.mode}"
                    )

            else:
                scroll_result = scroll_controller.process(
                    two_finger_active=False,
                    ry=None,
                    tracking_lost=True,
                )

            (
                raw_ratio,
                smoothed_ratio,
                hand_size,
                candidate,
                confirmed,
            ) = processor.process_frame(
                primary_landmarks is not None, measurements
            )

            # Report confirmed non-scroll gesture changes once, rather than every frame.
            if primary_landmarks is None or not two_finger_active:
                if confirmed != previous_interaction_state:
                    print(f"[STATE] {confirmed}")
                    previous_interaction_state = confirmed

            click_result = click_controller.process_gesture(confirmed)

            if click_result.click_triggered:
                print(
                    f"[CLICK PROBE] "
                    f"gesture={click_result.confirmed_gesture} "
                    f"armed={click_result.armed} "
                    f"click_event={click_result.click_triggered} "
                    f"executed={click_result.click_executed} "
                    f"mode={click_result.mode} "
                    f"reason={click_result.suppressed_reason}"
                )

            # Volume reuses the exact same smoothed thumb-index ratio used
            # above for PINCH/OPEN classification -- no new measurement.
            # Active only while confirmed OPEN and not paused, which keeps
            # it mutually exclusive with PINCH-driven clicking by
            # construction of the existing thresholds.
            volume_result = volume_controller.process(
                ratio=smoothed_ratio,
                active=(confirmed == "OPEN") and not paused,
            )

            if volume_result.executed:
                print(
                    f"[VOLUME] "
                    f"target={volume_result.target_percent:.1f}% "
                    f"mode={volume_result.mode}"
                )

            frame_count += 1
            elapsed = time.perf_counter() - fps_timer
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                fps_timer = time.perf_counter()

            recorder.log_row(
                frame_index=frame_index,
                fps=fps,
                hand_detected=primary_landmarks is not None,
                num_hands_detected=len(hand_landmarks_list),
                selected_hand_index=selected_hand_index,
                measurements=measurements,
            )
            frame_index += 1

            draw_signal_probe_panel(
                frame,
                fps=fps,
                hand_detected=primary_landmarks is not None,
                raw_ratio=raw_ratio,
                smoothed_ratio=smoothed_ratio,
                hand_size_px=hand_size,
                candidate_gesture=candidate,
                confirmed_gesture=confirmed,
                recording_status=recorder.status(),
            )

            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in QUIT_KEYS:
                break
            elif key in CURSOR_TOGGLE_KEYS:
                enabled = cursor_controller.toggle_enabled()
                print(f"[CURSOR] {'enabled' if enabled else 'disabled'}")
            elif key in RECORD_TOGGLE_KEYS:
                if recorder.is_recording:
                    recorder.stop()
                    print(
                        f"Recording stopped. {recorder.rows_written} rows written."
                    )
                else:
                    path = recorder.start()
                    print(f"Recording started -> {path}")
            elif key in RESET_KEYS:
                recorder.reset()
                print("Recording session reset.")
            elif key in LABEL_KEYS:
                recorder.set_label(chr(key))
                print(f"Label set to: {recorder.current_label}")

    finally:
        if capture is not None:
            capture.release()
        if landmarker is not None:
            landmarker.close()
        recorder.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(run())