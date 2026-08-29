"""CSV recording of per-frame measurements for Phase 2B experiments.

This module is intentionally isolated from measurements.py, landmarks.py,
and hand_selection.py. It only consumes the FrameMeasurements object those
modules already produce and writes it to disk. It contains no gesture
logic, no thresholds, and no interpretation of the data.

Labels applied here (see LABELS below) are experimenter-assigned segment
tags for later offline analysis. They are NOT gesture classifications and
must not be treated as such by any downstream code.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from measurements import FrameMeasurements


# Keyboard key (as typed digit) -> experimental segment label.
# These are descriptive tags only, chosen by the experimenter while
# recording, to make it possible to later slice the CSV by what the
# hand was doing. They carry no gesture meaning.
LABELS: dict[str, str] = {
    "0": "stationary_open",
    "1": "index_movement",
    "2": "open_hand",
    "3": "pinch",
    "4": "distance_change",
    "5": "hand_removed",
    "6": "two_hand_test",
    "7": "unlabeled",
}

DEFAULT_LABEL = LABELS["7"]  # "unlabeled"

CSV_HEADER: list[str] = [
    "timestamp",
    "frame_index",
    "fps",
    "hand_detected",
    "num_hands_detected",
    "selected_hand_index",
    "label",
    "index_norm_x",
    "index_norm_y",
    "index_norm_z",
    "index_pixel_x",
    "index_pixel_y",
    "thumb_norm_x",
    "thumb_norm_y",
    "thumb_norm_z",
    "thumb_pixel_x",
    "thumb_pixel_y",
    "thumb_index_dist_norm",
    "thumb_index_dist_px",
    "index_delta_norm_x",
    "index_delta_norm_y",
    "index_delta_norm_z",
    "index_delta_pixel_x",
    "index_delta_pixel_y",
    "finger_extended_index",
    "finger_extended_middle",
    "finger_extended_ring",
    "finger_extended_pinky",
    "finger_extended_thumb",
    "hand_size_px",
    "hand_relative_pinch_ratio",
]


@dataclass
class RecordingStatus:
    """Snapshot of recorder state, for on-screen display purposes."""

    is_recording: bool
    session_id: Optional[str]
    filepath: Optional[Path]
    rows_written: int
    current_label: str


class MeasurementRecorder:
    """Owns CSV file lifecycle and row writing for one recording session.

    A "session" begins when recording is turned on (R) and ends when
    recording is turned off (R again) or the session is reset (C). Each
    session gets its own timestamped CSV file, so starting/stopping
    repeatedly during one run of run_probe.py produces multiple files
    rather than appending to one growing file.
    """

    def __init__(self, output_dir: Path) -> None:
        self._output_dir = output_dir
        self._output_dir.mkdir(parents=True, exist_ok=True)

        self._recording = False
        self._session_id: Optional[str] = None
        self._filepath: Optional[Path] = None
        self._file = None
        self._writer: Optional[csv.DictWriter] = None
        self._rows_written = 0
        self._current_label = DEFAULT_LABEL

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def current_label(self) -> str:
        return self._current_label

    @property
    def filepath(self) -> Optional[Path]:
        return self._filepath

    @property
    def rows_written(self) -> int:
        return self._rows_written

    def set_label(self, key: str) -> bool:
        """Set current label from a keyboard digit. Returns True if the key mapped."""
        label = LABELS.get(key)
        if label is None:
            return False
        self._current_label = label
        return True

    def start(self) -> Path:
        """Begin a new recording session with a fresh timestamped CSV file."""
        if self._recording:
            return self._filepath  # type: ignore[return-value]

        self._session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._filepath = self._output_dir / f"measurements_{self._session_id}.csv"

        self._file = open(self._filepath, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_HEADER)
        self._writer.writeheader()
        self._file.flush()

        self._rows_written = 0
        self._recording = True

        return self._filepath

    def stop(self) -> None:
        """End the current recording session, closing the CSV file."""
        if not self._recording:
            return

        self._close_file()
        self._recording = False

    def reset(self) -> None:
        """Stop recording (if active) and discard current session state.

        This does not delete any previously written CSV file — it only
        closes the file handle and clears in-memory session identity so
        the next 'R' starts a genuinely new session/file.
        """
        self._close_file()
        self._recording = False
        self._session_id = None
        self._filepath = None
        self._rows_written = 0
        self._current_label = DEFAULT_LABEL

    def _close_file(self) -> None:
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None
            self._writer = None

    def status(self) -> RecordingStatus:
        return RecordingStatus(
            is_recording=self._recording,
            session_id=self._session_id,
            filepath=self._filepath,
            rows_written=self._rows_written,
            current_label=self._current_label,
        )

    def log_row(
        self,
        frame_index: int,
        fps: float,
        hand_detected: bool,
        num_hands_detected: int,
        selected_hand_index: Optional[int],
        measurements: Optional[FrameMeasurements],
    ) -> None:
        """Write one row. Safe to call every frame; no-ops if not recording.

        When hand_detected is False (or measurements is None), all
        measurement fields are written blank so gaps are visible in the
        CSV rather than silently absent rows.
        """
        if not self._recording or self._writer is None:
            return

        row: dict[str, object] = {
            "timestamp": datetime.now().isoformat(timespec="milliseconds"),
            "frame_index": frame_index,
            "fps": round(fps, 2),
            "hand_detected": hand_detected,
            "num_hands_detected": num_hands_detected,
            "selected_hand_index": (
                selected_hand_index if selected_hand_index is not None else ""
            ),
            "label": self._current_label,
        }

        for key in CSV_HEADER:
            if key not in row:
                row[key] = ""

        if measurements is not None:
            if measurements.index_tip is not None:
                idx = measurements.index_tip
                row["index_norm_x"] = idx.norm_x
                row["index_norm_y"] = idx.norm_y
                row["index_norm_z"] = idx.norm_z
                row["index_pixel_x"] = idx.pixel_x
                row["index_pixel_y"] = idx.pixel_y

            if measurements.thumb_tip is not None:
                th = measurements.thumb_tip
                row["thumb_norm_x"] = th.norm_x
                row["thumb_norm_y"] = th.norm_y
                row["thumb_norm_z"] = th.norm_z
                row["thumb_pixel_x"] = th.pixel_x
                row["thumb_pixel_y"] = th.pixel_y

            row["thumb_index_dist_norm"] = (
                measurements.thumb_index_distance_norm
                if measurements.thumb_index_distance_norm is not None
                else ""
            )
            row["thumb_index_dist_px"] = (
                measurements.thumb_index_distance_px
                if measurements.thumb_index_distance_px is not None
                else ""
            )

            if measurements.index_delta_norm is not None:
                dnx, dny, dnz = measurements.index_delta_norm
                row["index_delta_norm_x"] = dnx
                row["index_delta_norm_y"] = dny
                row["index_delta_norm_z"] = dnz

            if measurements.index_delta_px is not None:
                dpx, dpy = measurements.index_delta_px
                row["index_delta_pixel_x"] = dpx
                row["index_delta_pixel_y"] = dpy

            for finger in ("index", "middle", "ring", "pinky", "thumb"):
                state = measurements.finger_extended.get(finger)
                row[f"finger_extended_{finger}"] = (
                    "" if state is None else bool(state)
                )

            row["hand_size_px"] = (
                measurements.hand_size_px
                if measurements.hand_size_px is not None
                else ""
            )
            row["hand_relative_pinch_ratio"] = (
                measurements.hand_relative_pinch_ratio
                if measurements.hand_relative_pinch_ratio is not None
                else ""
            )

        self._writer.writerow(row)
        self._rows_written += 1

        # Flush periodically so data is inspectable / crash-safe without
        # a large performance cost from flushing every single frame.
        if self._rows_written % 30 == 0:
            self._file.flush()  # type: ignore[union-attr]

    def close(self) -> None:
        """Ensure the file is closed on shutdown, regardless of state."""
        self._close_file()