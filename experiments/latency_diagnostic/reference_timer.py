# reference_timer.py
"""
Standalone millisecond reference timer for capture-latency experiments.

Usage:
    python reference_timer.py

A window will appear showing a large MM:SS.mmm timer that starts at 00:00.000
when the program begins and increases monotonically.

At each display update, the script logs:
  - frame_update_index
  - displayed_timer_text (MM:SS.mmm)
  - elapsed_seconds (float)
  - python_perf_time (time.perf_counter() value at the moment of update)

to reference_timer_log.csv in the current directory.

Controls:
  - Press 'q' or ESC to quit.

Do NOT use this script to capture or process camera frames.
"""

import time
import csv
import cv2
import numpy as np


def main():
    cv2.namedWindow("Reference Timer", cv2.WINDOW_NORMAL)

    # Optional: set a reasonable initial size; user can resize freely
    cv2.resizeWindow("Reference Timer", 1280, 720)

    start_perf = time.perf_counter()

    log_path = "reference_timer_log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame_update_index",
            "displayed_timer_text",
            "elapsed_seconds",
            "python_perf_time"
        ])

        update_index = 0

        while True:
            now_perf = time.perf_counter()
            elapsed = now_perf - start_perf  # seconds

            minutes = int(elapsed // 60)
            seconds = elapsed % 60

            # Format as MM:SS.mmm
            text = f"{minutes:02d}:{seconds:06.3f}"

            # Create a black image
            height, width = 720, 1280
            img = np.zeros((height, width, 3), dtype=np.uint8)

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 3.0
            thickness = 8

            (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

            x = (width - text_w) // 2
            y = (height + text_h) // 2

            cv2.putText(img, text, (x, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

            cv2.imshow("Reference Timer", img)

            # Log each displayed update
            writer.writerow([
                update_index,
                text,
                f"{elapsed:.6f}",
                f"{now_perf:.6f}"
            ])

            update_index += 1

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()