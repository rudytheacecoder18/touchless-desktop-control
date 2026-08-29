# latency_diagnostic.py
import cv2
import time
import csv
import argparse
import os

def run_diagnostic(mode: str, camera_idx: int = 0, output_dir: str = "latency_logs"):
    os.makedirs(output_dir, exist_ok=True)
    mode = mode.upper()
    
    # 1. Backend & Buffer Configuration
    if mode == 'A':
        cap = cv2.VideoCapture(camera_idx)
    elif mode == 'B':
        cap = cv2.VideoCapture(camera_idx)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    elif mode == 'C':
        cap = cv2.VideoCapture(camera_idx, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        raise ValueError("Invalid mode. Choose A, B, or C.")

    if not cap.isOpened():
        print(f"Error: Unable to access camera at index {camera_idx} in Mode {mode}.")
        return

    # 2. Extract and Report Metadata
    backend = cap.getBackendName()
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    buf_size = cap.get(cv2.CAP_PROP_BUFFERSIZE)

    print(f"\n==========================================")
    print(f"   CAPTURE DIAGNOSTIC MODE: {mode}")
    print(f"==========================================")
    print(f"Backend:             {backend}")
    print(f"Resolution:          {int(width)}x{int(height)}")
    print(f"Reported FPS:        {fps}")
    print(f"CAP_PROP_BUFFERSIZE: {buf_size}")
    print(f"------------------------------------------")
    print("Controls: Press 'SPACE' or 's' to capture frame. Press 'q' or 'ESC' to exit.\n")

    csv_path = os.path.join(output_dir, f"test_{mode}_metadata.csv")
    csv_file = open(csv_path, mode='w', newline='')
    writer = csv.writer(csv_file)
    writer.writerow([
        "frame_id", 
        "mode", 
        "python_receipt_time_epoch_s", 
        "python_receipt_time_perf_s", 
        "image_filename"
    ])

    saved_count = 0

    while True:
        ret, frame = cap.read()
        receipt_epoch = time.time()
        receipt_perf = time.perf_counter()

        if not ret:
            print("Error: Blank frame received.")
            break

        # Display preview without corrupting saved raw frame
        display_frame = frame.copy()
        cv2.putText(display_frame, f"Mode {mode} | Captured: {saved_count}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow(f"Latency Diagnostic - Test {mode}", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('s'), 32):  # 's' or SPACE
            saved_count += 1
            img_filename = f"test_{mode}_frame_{saved_count:03d}.png"
            img_filepath = os.path.join(output_dir, img_filename)

            # Write pristine frame without text overlays
            cv2.imwrite(img_filepath, frame)

            writer.writerow([
                saved_count,
                mode,
                f"{receipt_epoch:.6f}",
                f"{receipt_perf:.6f}",
                img_filename
            ])
            print(f"[{mode} #{saved_count:02d}] Saved {img_filename} | t_perf={receipt_perf:.6f}s")

        elif key in (ord('q'), 27):  # 'q' or ESC
            break

    csv_file.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Test {mode} complete. Metadata log created at: {csv_path}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standalone Capture-Path Latency Diagnostic")
    parser.add_argument("--mode", type=str, required=True, choices=['A', 'B', 'C', 'a', 'b', 'c'],
                        help="Diagnostic mode (A, B, or C)")
    parser.add_argument("--camera", type=int, default=0, help="Camera Index (default: 0)")
    args = parser.parse_args()
    
    run_diagnostic(args.mode, args.camera)