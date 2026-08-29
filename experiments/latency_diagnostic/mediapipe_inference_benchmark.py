"""
Offline MediaPipe inference latency benchmark using pre-captured webcam frames.

Measures pure `detect_for_video()` latency in isolation on real camera frames
captured once into memory prior to the timing loop.

Run from project root or experiments/latency_diagnostic/:
    python experiments/latency_diagnostic/mediapipe_inference_benchmark.py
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
    _create_hand_landmarker,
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

            # Standard pipeline preprocessing (640x480 native resolution)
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


def run_benchmark(
    num_frames: int = DEFAULT_FRAMES, camera_index: int = CAMERA_INDEX
) -> int:
    landmarker = None
    try:
        # 1. Capture real frames into memory and release camera hardware
        mp_images = capture_real_frames(num_frames, camera_index)

        # 2. Instantiate exact landmarker configuration from run_probe.py
        landmarker = _create_hand_landmarker()

        print("\nStarting isolated MediaPipe detect_for_video() timing loop...")

        latencies_ms: list[float] = []
        timestamp_ms = 0

        # 3. Isolated timing loop measuring ONLY landmarker.detect_for_video()
        for mp_image in mp_images:
            timestamp_ms += 1
            t0 = time.perf_counter()
            landmarker.detect_for_video(mp_image, timestamp_ms)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        # 4. Partition into Warmup (first 20) and Steady-State (remaining)
        warmup_ms = latencies_ms[:20]
        steady_ms = latencies_ms[20:]

        print()
        print("=" * 60)
        print("MEDIAPIPE INFERENCE BENCHMARK REPORT")
        print("=" * 60)
        print(f"Total iterations: {len(latencies_ms)}")

        print_section_stats("Warmup Phase (First 20 calls)", warmup_ms)
        print_section_stats("Steady-State Phase (Remaining calls)", steady_ms)

        print()
        print("=" * 60)

        return 0

    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        if landmarker is not None:
            landmarker.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Isolated MediaPipe inference benchmark on pre-captured frames"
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

    return run_benchmark(
        num_frames=args.frames,
        camera_index=args.camera,
    )


if __name__ == "__main__":
    raise SystemExit(main())