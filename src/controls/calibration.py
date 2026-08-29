"""Diagnostic 5-point affine calibrator with 4 held-out validation targets."""

from __future__ import annotations

import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


class DiagnosticAffineCalibrator:
    """Computes a 2D affine matrix from 5 calibration points and tests against 4 held-out targets."""

    def __init__(self, screen_width: int = 1920, screen_height: int = 1080, sample_count: int = 15) -> None:
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.sample_count = sample_count

        # 5 Calibration Targets (Corners + Center)
        self.calib_targets: List[Tuple[str, Tuple[int, int]]] = [
            ("Top-Left", (int(0.1 * screen_width), int(0.1 * screen_height))),
            ("Top-Right", (int(0.9 * screen_width), int(0.1 * screen_height))),
            ("Center", (int(0.5 * screen_width), int(0.5 * screen_height))),
            ("Bottom-Left", (int(0.1 * screen_width), int(0.9 * screen_height))),
            ("Bottom-Right", (int(0.9 * screen_width), int(0.9 * screen_height))),
        ]

        # 4 Held-Out Validation Targets (Midpoints, NOT used in affine fitting)
        self.val_targets: List[Tuple[str, Tuple[int, int]]] = [
            ("Midpoint Top", (int(0.5 * screen_width), int(0.1 * screen_height))),
            ("Midpoint Bottom", (int(0.5 * screen_width), int(0.9 * screen_height))),
            ("Midpoint Left", (int(0.1 * screen_width), int(0.5 * screen_height))),
            ("Midpoint Right", (int(0.9 * screen_width), int(0.5 * screen_height))),
        ]

        self.collected_calib_samples: List[Tuple[float, float]] = []
        self.val_results: List[Dict[str, Any]] = []
        self.matrix: Optional[np.ndarray] = None
        self.is_calibrated: bool = False

        self.state: str = "IDLE"  # IDLE, CALIBRATING, VALIDATING, READY
        self.step_index: int = 0
        self.sample_buffer: List[Tuple[float, float]] = []

    @property
    def current_target_info(self) -> Optional[Tuple[str, Tuple[int, int]]]:
        if self.state == "CALIBRATING" and self.step_index < len(self.calib_targets):
            return self.calib_targets[self.step_index]
        elif self.state == "VALIDATING" and self.step_index < len(self.val_targets):
            return self.val_targets[self.step_index]
        return None

    def start_calibration(self) -> None:
        """Initialize calibration mode and reset samples."""
        self.collected_calib_samples.clear()
        self.val_results.clear()
        self.sample_buffer.clear()
        self.matrix = None
        self.is_calibrated = False
        self.state = "CALIBRATING"
        self.step_index = 0
        print("\n=== Starting Diagnostic Calibration Workflow ===")
        label, pt = self.calib_targets[0]
        print(f"[Calibration 1/5] Point index finger at '{label}' target {pt} and press SPACE.")

    def trigger_sample_capture(self) -> None:
        """Start buffering frame samples for the active step."""
        if self.state in ("CALIBRATING", "VALIDATING"):
            self.sample_buffer.clear()

    def process_frame_sample(self, norm_x: float, norm_y: float, capturing: bool) -> Optional[Dict[str, Any]]:
        """Accumulate frame samples when capturing trigger is active."""
        if not capturing or self.state not in ("CALIBRATING", "VALIDATING"):
            return None

        self.sample_buffer.append((norm_x, norm_y))

        if len(self.sample_buffer) >= self.sample_count:
            avg_x = float(np.mean([p[0] for p in self.sample_buffer]))
            avg_y = float(np.mean([p[1] for p in self.sample_buffer]))
            self.sample_buffer.clear()

            if self.state == "CALIBRATING":
                label, target_pt = self.calib_targets[self.step_index]
                self.collected_calib_samples.append((avg_x, avg_y))
                print(
                    f"-> Captured Calib Point {self.step_index + 1}/5 ({label}): "
                    f"Cam=({avg_x:.4f}, {avg_y:.4f}) -> Screen={target_pt}"
                )
                self.step_index += 1

                if self.step_index >= len(self.calib_targets):
                    fitted = self.fit()
                    if fitted:
                        self.state = "VALIDATING"
                        self.step_index = 0
                        v_label, v_pt = self.val_targets[0]
                        print("\n--- Calibration Fitted. Moving to Held-Out Validation Phase ---")
                        print(f"[Validation 1/4] Point index finger at '{v_label}' target {v_pt} and press SPACE.")
                    else:
                        self.state = "IDLE"
                        return {"type": "ERROR", "message": "Affine fit failed"}

                return {"type": "CALIB_STEP_COMPLETE", "collected": len(self.collected_calib_samples)}

            elif self.state == "VALIDATING":
                label, target_pt = self.val_targets[self.step_index]
                pred_x, pred_y = self.map_to_screen(avg_x, avg_y)
                err_px = float(np.sqrt((pred_x - target_pt[0]) ** 2 + (pred_y - target_pt[1]) ** 2))
                res = {
                    "label": label,
                    "target": target_pt,
                    "predicted": (pred_x, pred_y),
                    "error_px": round(err_px, 2),
                    "norm_cam": (round(avg_x, 4), round(avg_y, 4)),
                }
                self.val_results.append(res)
                print(
                    f"-> Captured Validation Point {self.step_index + 1}/4 ({label}): "
                    f"Predicted=({pred_x}, {pred_y}), Target={target_pt}, Error={err_px:.2f}px"
                )
                self.step_index += 1

                if self.step_index >= len(self.val_targets):
                    self.state = "READY"
                    self._print_validation_report()

                return {"type": "VAL_STEP_COMPLETE", "result": res}

        return {"type": "SAMPLING", "count": len(self.sample_buffer), "total": self.sample_count}

    def fit(self) -> bool:
        """Fit 2x3 affine matrix via ordinary least squares."""
        if len(self.collected_calib_samples) != len(self.calib_targets):
            return False

        src_pts = np.array(self.collected_calib_samples, dtype=np.float32)
        dst_pts = np.array([t[1] for t in self.calib_targets], dtype=np.float32)

        matrix, _ = cv2.estimateAffine2D(src_pts, dst_pts)
        if matrix is not None:
            self.matrix = matrix
            self.is_calibrated = True
            return True
        return False

    def map_to_screen(self, norm_x: float, norm_y: float) -> Tuple[int, int]:
        """Apply fitted affine transform matrix to camera coordinate."""
        if not self.is_calibrated or self.matrix is None:
            raise RuntimeError("Calibrator is not fitted.")

        pt = np.array([norm_x, norm_y, 1.0], dtype=np.float32)
        screen_pt = self.matrix @ pt

        screen_x = max(0, min(int(round(screen_pt[0])), self.screen_width - 1))
        screen_y = max(0, min(int(round(screen_pt[1])), self.screen_height - 1))

        return screen_x, screen_y

    def _print_validation_report(self) -> None:
        print("\n=======================================================")
        print("    DIAGNOSTIC AFFINE VALIDATION TEST REPORT")
        print("=======================================================")
        print(f"Screen Resolution: {self.screen_width}x{self.screen_height}")
        print("Fitted 2x3 Affine Matrix:")
        print(self.matrix)
        print("-------------------------------------------------------")
        print(f"{'Target Label':<18} | {'Target Screen':<12} | {'Predicted Screen':<16} | {'Error (px)':<10}")
        print("-------------------------------------------------------")
        errors = []
        for r in self.val_results:
            errors.append(r["error_px"])
            print(
                f"{r['label']:<18} | {str(r['target']):<12} | {str(r['predicted']):<16} | {r['error_px']:<10.2f}"
            )
        print("-------------------------------------------------------")
        if errors:
            print(f"Mean Validation Error : {np.mean(errors):.2f} px")
            print(f"Max Validation Error  : {np.max(errors):.2f} px")
            print(f"Min Validation Error  : {np.min(errors):.2f} px")
        print("=======================================================\n")

    def reset(self) -> None:
        """Reset calibration and clear stored values."""
        self.collected_calib_samples.clear()
        self.val_results.clear()
        self.sample_buffer.clear()
        self.matrix = None
        self.is_calibrated = False
        self.state = "IDLE"
        self.step_index = 0
        print("[INFO] Calibration cleared. Reverting to active-region default mapping.")