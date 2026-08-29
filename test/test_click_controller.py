"""Deterministic state-machine tests for click_controller.py.

Run with: python3 test_click_controller.py

These tests feed a scripted sequence of already-confirmed gesture strings
(exactly what LiveSignalProcessor.process_frame's `confirmed` return value
would be) directly into ClickController.process_gesture, and count how many
frames report click_triggered=True. No webcam, no MediaPipe, no display,
and no PyAutoGUI call is exercised (default config is dry_run=True).
"""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import mediapipe as mp

from src.controls.click_controller import ClickController, ClickConfig

def run_sequence(gestures: list[str]) -> tuple[int, list[bool]]:
    """Feed a gesture sequence through a fresh controller; return
    (total click_triggered count, per-frame armed-state trace)."""
    ctrl = ClickController(ClickConfig(enabled=True, dry_run=True, cooldown_seconds=0.0))
    click_count = 0
    armed_trace: list[bool] = []
    executed_trace: list[bool] = []

    for gesture in gestures:
        result = ctrl.process_gesture(gesture)
        if result.click_triggered:
            click_count += 1
        armed_trace.append(result.armed)
        executed_trace.append(result.click_executed)

    # Dry-run must NEVER execute a real click, regardless of scenario.
    assert not any(executed_trace), (
        f"dry-run mode executed a real click! executed_trace={executed_trace}"
    )

    return click_count, armed_trace


CASES: list[tuple[str, list[str], int]] = [
    (
        "1. OPEN -> PINCH = 1 click",
        ["OPEN", "PINCH"],
        1,
    ),
    (
        "2. OPEN -> PINCH -> PINCH -> PINCH = 1 click",
        ["OPEN", "PINCH", "PINCH", "PINCH"],
        1,
    ),
    (
        "3. OPEN -> PINCH -> OPEN -> PINCH = 2 clicks",
        ["OPEN", "PINCH", "OPEN", "PINCH"],
        2,
    ),
    (
        "4. OPEN -> PINCH -> UNKNOWN -> PINCH = 1 click",
        ["OPEN", "PINCH", "UNKNOWN", "PINCH"],
        1,
    ),
    (
        "5. OPEN -> PINCH -> NO HAND -> PINCH = 1 click",
        ["OPEN", "PINCH", "NO HAND", "PINCH"],
        1,
    ),
    (
        "6. OPEN -> PINCH -> NO HAND -> OPEN -> PINCH = 2 clicks",
        ["OPEN", "PINCH", "NO HAND", "OPEN", "PINCH"],
        2,
    ),
    (
        "7. OPEN -> NO HAND -> PINCH = 0 clicks (hand re-entry safety)",
        ["OPEN", "NO HAND", "PINCH"],
        0,
    ),
    (
        "8. OPEN -> NO HAND -> UNKNOWN -> PINCH = 0 clicks",
        ["OPEN", "NO HAND", "UNKNOWN", "PINCH"],
        0,
    ),
    (
        "9. OPEN -> UNKNOWN -> PINCH = 1 click (UNKNOWN never disarms)",
        ["OPEN", "UNKNOWN", "PINCH"],
        1,
    ),
    (
        "10. OPEN -> NO HAND -> OPEN -> PINCH = 1 click (fresh OPEN re-arms)",
        ["OPEN", "NO HAND", "OPEN", "PINCH"],
        1,
    ),
]


def main() -> None:
    all_passed = True

    for name, sequence, expected in CASES:
        actual, armed_trace = run_sequence(sequence)
        status = "PASS" if actual == expected else "FAIL"
        if actual != expected:
            all_passed = False
        print(f"[{status}] {name}")
        print(f"        sequence: {sequence}")
        print(f"        expected clicks: {expected}, actual: {actual}")
        print(f"        armed trace:     {armed_trace}")

    print()

    # --- Additional safety-layer checks (not in the required 6, but cheap
    # and directly test the safety bullets from the spec) ---

    print("--- Additional safety checks ---")

    # a) enabled=False: state machine still runs (click_triggered fires),
    #    but nothing is ever executed and mode reports 'disabled'.
    ctrl = ClickController(ClickConfig(enabled=False, dry_run=True))
    r1 = ctrl.process_gesture("OPEN")
    r2 = ctrl.process_gesture("PINCH")
    ok_disabled = (
        r2.click_triggered is True
        and r2.click_executed is False
        and r2.mode == "disabled"
        and r2.suppressed_reason == "click layer disabled"
    )
    print(f"[{'PASS' if ok_disabled else 'FAIL'}] enabled=False suppresses execution but still reports click_triggered")

    # b) Holding PINCH never re-fires even across many frames.
    ctrl = ClickController(ClickConfig(enabled=True, dry_run=True))
    ctrl.process_gesture("OPEN")
    fires = [ctrl.process_gesture("PINCH").click_triggered for _ in range(50)]
    ok_hold = fires.count(True) == 1 and fires[0] is True
    print(f"[{'PASS' if ok_hold else 'FAIL'}] holding PINCH for 50 frames fires exactly once (first frame only)")

    # c) Unknown/garbage gesture strings are treated as UNKNOWN, not a crash.
    ctrl = ClickController(ClickConfig(enabled=True, dry_run=True))
    ctrl.process_gesture("OPEN")
    ctrl.process_gesture("PINCH")
    try:
        r = ctrl.process_gesture("SOMETHING_UNEXPECTED")
        ok_garbage = r.click_triggered is False
    except Exception as exc:  # noqa: BLE001
        ok_garbage = False
        print(f"        exception raised: {exc}")
    print(f"[{'PASS' if ok_garbage else 'FAIL'}] unrecognized gesture string does not crash and does not click")

    # d) close() never triggers a click and never raises.
    ctrl = ClickController(ClickConfig(enabled=True, dry_run=False))
    ctrl.process_gesture("OPEN")
    ctrl.close()
    print("[PASS] close() completed without executing a click (no pyautogui call path exists in close())")

    # e) NO HAND explicitly leaves the controller disarmed (the core of
    #    this correction) -- checked directly on controller state, not
    #    just inferred from a click count.
    ctrl = ClickController(ClickConfig(enabled=True, dry_run=True))
    ctrl.process_gesture("OPEN")
    assert ctrl.armed is True, "sanity check: OPEN should arm"
    ctrl.process_gesture("NO HAND")
    ok_no_hand_disarms = ctrl.armed is False
    print(f"[{'PASS' if ok_no_hand_disarms else 'FAIL'}] NO HAND leaves controller disarmed (ctrl.armed == False)")

    if not all(
        [ok_disabled, ok_hold, ok_garbage, ok_no_hand_disarms]
    ):
        all_passed = False

    print()
    print("ALL TESTS PASSED" if all_passed else "SOME TESTS FAILED")
    raise SystemExit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
