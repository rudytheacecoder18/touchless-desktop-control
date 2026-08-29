"""
Non-invasive pipeline latency profiler.

Measures the existing webcam -> MediaPipe -> measurements ->
gesture-processing pipeline without recording CSV data or
changing production processing parameters.

Run from:
    experiments/latency_diagnostic/

Example:
    python pipeline_latency_profiler.py --frames 1000
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp

# Project root:
# touchless-desktop-control/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Existing hand-processing modules live here.
HAND_PROBE_DIR = PROJECT_ROOT / "experiments" / "hand_landmark_probe"

if str(HAND_PROBE_DIR) not in sys.path:
    sys.path.insert(0, str(HAND_PROBE_DIR))

# run_probe.py lives in this directory.
EXPERIMENT_DIR = Path(__file__).resolve().parent

if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from hand_selection import select_primary_hand
from measurements import FrameMeasurements, LandmarkPoint, compute_measurements

from run_probe import (
    CAMERA_INDEX,
    LiveSignalProcessor,
    MODEL_PATH,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_FRAMES = 1000
LONG_FRAME_MS = 50.0

WINDOW_NAME = "Pipeline Latency Profiler"
QUIT_KEYS = {ord("q"), ord("Q"), 27}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def percentile(values: list[float], p: float) -> float:
    """Return percentile using linear interpolation."""
    if not values:
        return 0.0

    ordered = sorted(values)

    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * (p / 100.0)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)

    fraction = position - lower

    return ordered[lower] + (
        ordered[upper] - ordered[lower]
    ) * fraction


def jitter(values: list[float]) -> float:
    """Return standard deviation of frame intervals."""
    if len(values) < 2:
        return 0.0

    return statistics.stdev(values)


def print_stats(name: str, values_seconds: list[float]) -> None:
    """Print timing statistics in milliseconds."""
    if not values_seconds:
        print(f"\n{name}")
        print("  No samples")
        return

    values_ms = [value * 1000.0 for value in values_seconds]

    print(f"\n{name}")
    print(f"  Samples: {len(values_ms)}")
    print(f"  Mean:    {statistics.mean(values_ms):8.3f} ms")
    print(f"  P50:     {percentile(values_ms, 50):8.3f} ms")
    print(f"  P90:     {percentile(values_ms, 90):8.3f} ms")
    print(f"  P95:     {percentile(values_ms, 95):8.3f} ms")
    print(f"  Max:     {max(values_ms):8.3f} ms")
    print(f"  Jitter:  {statistics.stdev(values_ms):8.3f} ms"
          if len(values_ms) >= 2 else
          "  Jitter:       N/A")


# ---------------------------------------------------------------------------
# MediaPipe
# ---------------------------------------------------------------------------

def create_hand_landmarker():
    """Create the same Hand Landmarker configuration as run_probe.py."""
    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f"Hand Landmarker model not found: {MODEL_PATH}"
        )

    base_options = mp.tasks.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    )

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    return mp.tasks.vision.HandLandmarker.create_from_options(options)


# ---------------------------------------------------------------------------
# Main profiler
# ---------------------------------------------------------------------------

def run_profiler(
    frames_to_measure: int = DEFAULT_FRAMES,
    camera_index: int = CAMERA_INDEX,
) -> int:

    capture = None
    landmarker = None

    # Timing samples.
    frame_intervals: list[float] = []

    capture_times: list[float] = []
    preprocessing_times: list[float] = []
    mediapipe_times: list[float] = []
    hand_selection_times: list[float] = []
    measurement_times: list[float] = []
    gesture_times: list[float] = []
    display_times: list[float] = []
    total_processing_times: list[float] = []

    long_frame_count = 0

    try:
        # ---------------------------------------------------------------
        # Setup
        # ---------------------------------------------------------------

        landmarker = create_hand_landmarker()

        capture = cv2.VideoCapture(camera_index)

        if not capture.isOpened():
            raise RuntimeError(
                f"Webcam unavailable: camera index {camera_index}."
            )

        print()
        print("=" * 60)
        print("PIPELINE LATENCY PROFILER")
        print("=" * 60)
        print(f"Frames to measure: {frames_to_measure}")
        print(f"Camera index:      {camera_index}")
        print()
        print("Recording:         OFF")
        print("CSV writing:       OFF")
        print("Production params: UNCHANGED")
        print()
        print("Press Q or ESC to stop early.")
        print("=" * 60)

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        processor = LiveSignalProcessor()

        previous_index_tip: LandmarkPoint | None = None

        previous_frame_time: float | None = None

        timestamp_ms = 0
        measured_frames = 0

        # ---------------------------------------------------------------
        # Profiling loop
        # ---------------------------------------------------------------

        while measured_frames < frames_to_measure:

            loop_start = time.perf_counter()

            # -----------------------------------------------------------
            # Camera / frame receipt
            # -----------------------------------------------------------

            capture_start = time.perf_counter()

            ok, frame = capture.read()

            capture_end = time.perf_counter()

            if not ok or frame is None:
                raise RuntimeError("Failed to read frame.")

            capture_time = capture_end - capture_start
            capture_times.append(capture_time)

            # Frame interval is measured between frame receipts.
            if previous_frame_time is not None:
                interval = capture_end - previous_frame_time
                frame_intervals.append(interval)

            previous_frame_time = capture_end

            # -----------------------------------------------------------
            # Preprocessing
            # -----------------------------------------------------------

            preprocess_start = time.perf_counter()

            frame = cv2.flip(frame, 1)

            frame_height, frame_width = frame.shape[:2]

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )

            preprocess_end = time.perf_counter()

            preprocessing_times.append(
                preprocess_end - preprocess_start
            )

            # -----------------------------------------------------------
            # MediaPipe
            # -----------------------------------------------------------

            timestamp_ms += 1

            mediapipe_start = time.perf_counter()

            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms,
            )

            mediapipe_end = time.perf_counter()

            mediapipe_times.append(
                mediapipe_end - mediapipe_start
            )

            hand_landmarks_list = result.hand_landmarks or []

            # -----------------------------------------------------------
            # Hand selection
            # -----------------------------------------------------------

            selection_start = time.perf_counter()

            primary_landmarks = select_primary_hand(
                hand_landmarks_list
            )

            selection_end = time.perf_counter()

            hand_selection_times.append(
                selection_end - selection_start
            )

            # -----------------------------------------------------------
            # Measurements
            # -----------------------------------------------------------

            measurement_start = time.perf_counter()

            measurements: FrameMeasurements | None = None

            if primary_landmarks is not None:

                measurements = compute_measurements(
                    primary_landmarks,
                    frame_width,
                    frame_height,
                    previous_index_tip=previous_index_tip,
                )

                previous_index_tip = measurements.index_tip

            else:
                previous_index_tip = None

            measurement_end = time.perf_counter()

            measurement_times.append(
                measurement_end - measurement_start
            )

            # -----------------------------------------------------------
            # Gesture processing
            # -----------------------------------------------------------

            gesture_start = time.perf_counter()

            processor.process_frame(
                primary_landmarks is not None,
                measurements,
            )

            gesture_end = time.perf_counter()

            gesture_times.append(
                gesture_end - gesture_start
            )

            # -----------------------------------------------------------
            # Display
            #
            # Display is measured separately because it is not part of
            # the computational processing path itself.
            # -----------------------------------------------------------

            display_start = time.perf_counter()

            display_frame = frame.copy()

            cv2.putText(
                display_frame,
                f"Profiler: {measured_frames + 1}/{frames_to_measure}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            cv2.imshow(WINDOW_NAME, display_frame)

            key = cv2.waitKey(1) & 0xFF

            display_end = time.perf_counter()

            display_times.append(
                display_end - display_start
            )

            # -----------------------------------------------------------
            # Total processing time
            #
            # From immediately after frame receipt through the end of
            # display handling.
            # -----------------------------------------------------------

            loop_end = time.perf_counter()

            total_processing = loop_end - capture_end

            total_processing_times.append(
                total_processing
            )

            if total_processing * 1000.0 >= LONG_FRAME_MS:
                long_frame_count += 1

            measured_frames += 1

            if key in QUIT_KEYS:
                print("\nStopped early by user.")
                break

        # ---------------------------------------------------------------
        # Report
        # ---------------------------------------------------------------

        print()
        print("=" * 60)
        print("PIPELINE LATENCY REPORT")
        print("=" * 60)

        print(f"\nFrames measured: {measured_frames}")

        # Frame cadence.
        print_stats(
            "Frame interval",
            frame_intervals,
        )

        if frame_intervals:
            intervals_ms = [
                value * 1000.0
                for value in frame_intervals
            ]

            median_interval = percentile(intervals_ms, 50)

            if median_interval > 0:
                effective_fps = 1000.0 / median_interval
            else:
                effective_fps = 0.0

            print(
                f"  Effective FPS (P50): "
                f"{effective_fps:.2f}"
            )

        print_stats(
            "Camera / cap.read()",
            capture_times,
        )

        print_stats(
            "Preprocessing",
            preprocessing_times,
        )

        print_stats(
            "MediaPipe",
            mediapipe_times,
        )

        print_stats(
            "Hand selection",
            hand_selection_times,
        )

        print_stats(
            "Measurements",
            measurement_times,
        )

        print_stats(
            "Gesture processing",
            gesture_times,
        )

        print_stats(
            "Display handling",
            display_times,
        )

        print_stats(
            "Total processing",
            total_processing_times,
        )

        print()
        print("-" * 60)
        print("LONG-FRAME SUMMARY")
        print("-" * 60)
        print(
            f"Threshold:       {LONG_FRAME_MS:.1f} ms"
        )
        print(
            f"Long frames:     {long_frame_count}"
        )

        if measured_frames:
            print(
                f"Long-frame rate: "
                f"{100.0 * long_frame_count / measured_frames:.2f}%"
            )

        print()
        print("=" * 60)
        print("DIAGNOSTIC INTERPRETATION")
        print("=" * 60)

        if mediapipe_times:
            mp_p95_ms = percentile(
                [x * 1000.0 for x in mediapipe_times],
                95,
            )

            if mp_p95_ms >= 40.0:
                print(
                    "MediaPipe P95 is relatively high. "
                    "Inference deserves investigation."
                )
            else:
                print(
                    "MediaPipe P95 is below 40 ms."
                )

        if total_processing_times:
            total_p95_ms = percentile(
                [x * 1000.0 for x in total_processing_times],
                95,
            )

            print(
                f"Total processing P95: "
                f"{total_p95_ms:.3f} ms"
            )

        print()
        print(
            "IMPORTANT: This report identifies candidates; "
            "it does not authorize an optimization."
        )
        print(
            "Make ONE evidence-based change, then rerun "
            "the profiler and physical A/B test."
        )

        return 0

    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    finally:
        if capture is not None:
            capture.release()

        if landmarker is not None:
            landmarker.close()

        cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Non-invasive pipeline latency profiler"
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=DEFAULT_FRAMES,
        help="Number of frames to measure (default: 1000)",
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=CAMERA_INDEX,
        help="Camera index (default: 0)",
    )

    args = parser.parse_args()

    if args.frames <= 0:
        parser.error("--frames must be greater than zero")

    return run_profiler(
        frames_to_measure=args.frames,
        camera_index=args.camera,
    )


if __name__ == "__main__":
    raise SystemExit(main())