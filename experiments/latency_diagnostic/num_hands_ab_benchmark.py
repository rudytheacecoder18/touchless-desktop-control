"""
Diagnostic A/B Benchmark: num_hands=2 vs num_hands=1.

Measures isolated `detect_for_video()` latency on identical pre-captured real webcam frames
to determine whether multi-hand tracking materially contributes to MediaPipe inference latency.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp

# Project root setup matching pipeline_latency_profiler.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
HAND_PROBE_DIR = PROJECT_ROOT / "experiments" / "hand_landmark_probe"

if str(HAND_PROBE_DIR) not in sys.path:
    sys.path.insert(0, str(HAND_PROBE_DIR))

from run_probe import (
    CAMERA_INDEX,
    MODEL_PATH,
)

DEFAULT_FRAMES = 100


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

    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def print_section_stats(name: str, values_ms: list[float]) -> None:
    """Print detailed timing statistics in milliseconds."""
    if not values_ms:
        print(f"\n{name}")
        print("  No samples")
        return

    print(f"\n{name}")
    print(f"  Count: {len(values_ms)}")
    print(f"  Mean:  {statistics.mean(values_ms):8.3f} ms")
    print(f"  P50:   {percentile(values_ms, 50):8.3f} ms")
    print(f"  P90:   {percentile(values_ms, 90):8.3f} ms")
    print(f"  P95:   {percentile(values_ms, 95):8.3f} ms")
    print(f"  Max:   {max(values_ms):8.3f} ms")


def create_hand_landmarker(num_hands: int):
    """Create HandLandmarker instance with specific num_hands parameter."""
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Hand Landmarker model not found: {MODEL_PATH}")

    base_options = mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def capture_real_frames(
    num_frames: int, camera_index: int
) -> list[mp.Image]:
    """Capture real webcam frames into memory as mp.Image objects and release camera."""
    print(f"Capturing {num_frames} real webcam frames from camera index {camera_index}...")
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Webcam unavailable: camera index {camera_index}.")

    mp_images: list[mp.Image] = []
    try:
        for i in range(num_frames):
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"Failed to read frame {i + 1}/{num_frames}.")

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )
            mp_images.append(mp_image)
    finally:
        capture.release()
        print("Webcam released.")

    return mp_images


def benchmark_variant(
    mp_images: list[mp.Image], num_hands: int, label: str
) -> list[float]:
    """Run isolated benchmark for a specific num_hands configuration."""
    print()
    print("-" * 60)
    print(f"CONFIGURATION: {label}")
    print("-" * 60)
    print(f"  Model path:                     {MODEL_PATH.name}")
    print(f"  Running mode:                   VIDEO")
    print(f"  num_hands:                      {num_hands}")
    print(f"  min_hand_detection_confidence:  0.5")
    print(f"  min_hand_presence_confidence:   0.5")
    print(f"  min_tracking_confidence:        0.5")
    print("-" * 60)

    landmarker = None
    try:
        landmarker = create_hand_landmarker(num_hands=num_hands)
        latencies_ms: list[float] = []
        timestamp_ms = 0

        for mp_image in mp_images:
            timestamp_ms += 1
            t0 = time.perf_counter()
            landmarker.detect_for_video(mp_image, timestamp_ms)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        return latencies_ms
    finally:
        if landmarker is not None:
            landmarker.close()


def run_ab_benchmark(
    num_frames: int = DEFAULT_FRAMES, camera_index: int = CAMERA_INDEX
) -> int:
    try:
        # 1. Capture real frames into memory once and release camera
        mp_images = capture_real_frames(num_frames, camera_index)

        # 2. Run Variant A (num_hands=2)
        latencies_a = benchmark_variant(
            mp_images, num_hands=2, label="Variant A (num_hands=2)"
        )

        # 3. Run Variant B (num_hands=1)
        latencies_b = benchmark_variant(
            mp_images, num_hands=1, label="Variant B (num_hands=1)"
        )

        # 4. Partition into steady-state (discard first 20 calls as warmup)
        steady_a = latencies_a[20:]
        steady_b = latencies_b[20:]

        # 5. Output comparison report
        print()
        print("=" * 60)
        print("NUM_HANDS A/B DIAGNOSTIC BENCHMARK REPORT")
        print("=" * 60)
        print(f"Total frame iterations per variant: {len(mp_images)}")
        print(f"Steady-state sample count per variant: {len(steady_a)}")

        print_section_stats("Variant A (num_hands=2) - Steady State", steady_a)
        print_section_stats("Variant B (num_hands=1) - Steady State", steady_state_b := steady_b)

        if steady_a and steady_b:
            p50_a = percentile(steady_a, 50)
            p50_b = percentile(steady_b, 50)
            delta_p50 = p50_a - p50_b

            p95_a = percentile(steady_a, 95)
            p95_b = percentile(steady_b, 95)
            delta_p95 = p95_a - p95_b

            print()
            print("-" * 60)
            print("COMPARATIVE DELTA (Variant A - Variant B)")
            print("-" * 60)
            print(f"  P50 Delta: {delta_p50:+8.3f} ms")
            print(f"  P95 Delta: {delta_p95:+8.3f} ms")

        print()
        print("=" * 60)
        return 0

    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Diagnostic A/B benchmark: num_hands=2 vs num_hands=1"
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=DEFAULT_FRAMES,
        help="Number of real frames to capture and test (default: 100)",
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

    return run_ab_benchmark(
        num_frames=args.frames,
        camera_index=args.camera,
    )


if __name__ == "__main__":
    raise SystemExit(main())