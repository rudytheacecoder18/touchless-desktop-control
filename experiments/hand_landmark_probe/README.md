# Hand Landmark Probe — CV Experiment

Isolated measurement prototype for observing MediaPipe hand-landmark data from the webcam **before** finalizing gesture thresholds.

This experiment does **not** implement desktop control, gesture commands, or the final gesture classifier.

## Purpose

We are testing:

- Whether the default webcam and MediaPipe hand tracking are stable enough for real-time observation
- Raw landmark coordinates and movement noise for candidate gestures G01–G05
- Provisional finger-extension signals (not final gesture rules)
- Normalized thumb-index distance behavior for future G04 calibration
- Frame-to-frame index fingertip movement for future G01/G03 discrimination

All gesture thresholds remain **intentionally TBD**.

## Install

From the repository root:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
cd experiments/hand_landmark_probe
python run_probe.py
```

Quit with **Q** or **ESC**.

## What the Window Shows

| Measurement | Meaning |
|---|---|
| FPS | Processing/render rate of the probe loop |
| Index fingertip X, Y, Z | Landmark 8 in normalized MediaPipe space and pixel coordinates |
| Thumb fingertip X, Y, Z | Landmark 4 in normalized MediaPipe space and pixel coordinates |
| Z note | MediaPipe **relative/estimated depth**, not physical centimeters |
| Thumb-index distance (normalized 3D) | Geometric distance in normalized landmark space; useful for future G04 volume experiments |
| Thumb-index distance (pixel 2D) | Image-plane distance for intuition only |
| Index movement ΔX, ΔY, ΔZ | Raw frame-to-frame change in index fingertip position |
| Index movement Δpixel X, Y | Raw pixel movement of index fingertip |
| Finger extended (provisional) | Simple tip-vs-PIP distance-to-wrist rule; **not** the final gesture classifier |

If multiple hands appear, the **largest detected hand** is used for measurements.

## Error Handling

The probe exits safely with a message if:

- the webcam is unavailable
- MediaPipe fails to initialize
- frame capture fails

Resources are released on quit or failure.

## Files

| File | Role |
|---|---|
| `run_probe.py` | Entry point, webcam loop, quit handling |
| `hand_selection.py` | Select largest hand when multiple are detected |
| `measurements.py` | Compute distances, movement, provisional finger extension |
| `landmarks.py` | MediaPipe landmark index constants |
| `display.py` | Overlay drawing and on-screen measurement panel |

## Candidate Gesture Observation Guide

Use this probe to collect informal observations only:

| Gesture | What to observe |
|---|---|
| G01 Index cursor | Index tip norm/pixel position stability; raw ΔX/ΔY/ΔZ while moving; index extended vs other fingers |
| G02 Click pose | Index+middle extension pattern; how often provisional rules overlap with G01/G03; movement magnitude near zero during hold |
| G03 Scroll | Two-finger pose plus sustained vertical ΔY; distinguish static pose from vertical movement |
| G04 Volume | Normalized thumb-index distance range while opening/closing pinch; noise and drift at different hand distances |
| G05 Open palm | All finger extension flags; stability duration before values settle; transition behavior from other poses |

Record notes manually for now. No thresholds should be chosen from a single short session.

## Out of Scope

- Desktop automation
- PyAutoGUI or OS actions
- Volume APIs
- Final gesture classification
- ML training
- Calibration UI
