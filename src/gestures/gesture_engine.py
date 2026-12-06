"""Frame-to-frame signal smoothing and gesture classification.

This module deliberately contains no camera, UI, recording, or desktop-control
dependencies. It preserves the probe's existing signal-processing behavior.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from experiments.hand_landmark_probe.measurements import FrameMeasurements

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
        self.smoothed_ring_pinky_ratio: float | None = None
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
            # Ring-pinky smoothing is independent of the FIST/PINCH/OPEN
            # decision below -- it feeds the separate volume posture (see
            # run()'s volume_active_posture), not this classifier's output.
            # Same EMA pattern/alpha as the existing thumb-index smoothing,
            # reused rather than introducing a second smoothing mechanism.
            raw_ring_pinky_ratio = measurements.hand_relative_ring_pinky_ratio
            if raw_ring_pinky_ratio is not None:
                if self.smoothed_ring_pinky_ratio is None:
                    self.smoothed_ring_pinky_ratio = raw_ring_pinky_ratio
                else:
                    self.smoothed_ring_pinky_ratio = (
                        EMA_ALPHA * raw_ring_pinky_ratio
                        + (1.0 - EMA_ALPHA) * self.smoothed_ring_pinky_ratio
                    )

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


