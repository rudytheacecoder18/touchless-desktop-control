# Gesture Specification

## AI-Powered Touchless Desktop Control System Using Computer Vision for Real-Time Human-Computer Interaction

| Document | Value |
|---|---|
| Document ID | GEST-SPEC-001 |
| Version | 1.0 |
| Status | Reviewed — Phase 0 Specification (numeric thresholds experimentally determined) |
| Last Updated | 2026-08-18 |
| Related Document | `docs/requirements.md` |

---

## 1. Purpose of This Document

This document defines the gesture set, classifier outputs, discrimination rules, and validation approach for the touchless desktop control system. It describes intended gesture purpose, interaction type, feature basis, expected actions, calibration needs, and validation status.

Geometric conditions, temporal thresholds, stability durations, movement sensitivity, and related numeric parameters **shall be validated experimentally** after the hand-landmark prototype is implemented. Category-level behavior and design decisions referenced here are reviewed and finalized; numeric thresholds are not.

---

## 2. Specification Status

| Term | Meaning |
|---|---|
| Reviewed | Category-level gesture behavior and design decisions are finalized |
| Candidate geometry/timing | Proposed landmark logic subject to experimental threshold calibration |
| To validate experimentally | Numeric parameters and final geometric rules not yet frozen |
| Final numeric freeze | Occurs only after validation criteria are satisfied and results are recorded |

No arbitrary numerical thresholds are assigned in this document. Threshold values are **to be experimentally determined**.

---

## 3. Classifier Output States

The gesture classifier shall support the following first-class outputs:

| Output | Type | Desktop Action |
|---|---|---|
| G01 | Continuous gesture | Cursor movement |
| G02 | Discrete gesture | Left click |
| G03 | Continuous gesture | Scroll up/down |
| G04 | Continuous gesture | System-wide master volume change |
| G05 | State/control gesture | Transition control mode **ENABLED** → **PAUSED** |
| NO_GESTURE | Idle classifier state | No desktop action |

A detected hand does not imply that one of G01–G05 must be active. When the classifier output is **NO_GESTURE**, the system shall produce no desktop action.

---

## 4. Control Mode Interaction

| Control Mode | Gesture Command Behavior |
|---|---|
| ENABLED | G01–G04 may produce desktop actions when recognized and valid; G05 may transition mode to **PAUSED** |
| PAUSED | All gesture-driven desktop commands are suppressed |

G05 is the pause gesture. It transitions control mode from **ENABLED** to **PAUSED**. Re-enable is performed only through the dedicated keyboard hotkey defined in `docs/requirements.md`. Automatic timeout reactivation shall not be used.

---

## 5. Landmark and Feature Basis

Gesture recognition for the core system shall use MediaPipe hand landmarks and derived features. Recognition inputs may include:

- Finger states (extended, folded, grouped, or inactive)
- Relative landmark positions within the hand
- Scale-normalized distances between selected landmarks
- Angles between selected landmark triplets or vectors
- Temporal movement of landmarks across frames
- Temporal stability of a gesture condition over consecutive frames

### 5.1 Normalization Requirement

For every gesture, thresholds and comparison values **shall use scale-normalized or relative features where appropriate** rather than relying on raw pixel distances.

Examples of acceptable normalization approaches include:

- Distance divided by palm width or hand bounding-box scale
- Ratios between two landmark distances
- Angular features independent of absolute image scale
- Movement normalized by hand size per frame

The exact landmark pair, reference frame, and normalization formula for each gesture are **to be experimentally determined**. Raw pixel thresholds may be used only during early prototyping and should not be treated as final unless normalization proves unsuitable during validation.

---

## 6. Gesture Precedence

When more than one gesture interpretation could apply within the same processing cycle, category-level precedence is frozen as:

**State/control gestures > discrete gestures > continuous gestures**

| Precedence | Category | Gesture |
|---|---|---|
| Highest | State/control | G05 |
| Middle | Discrete | G02 |
| Lowest | Continuous | G01, G03, G04 |

G05 therefore has highest precedence over all other gestures. Exact numeric tie-break thresholds remain experimentally determined.

---

## 7. Candidate Gesture Table

| Gesture ID | Candidate Gesture | Purpose | Interaction Type | Landmark / Features Used | Candidate Trigger Condition | Action | Parameters to Calibrate | Failure / Ambiguity Considerations | Validation Status |
|---|---|---|---|---|---|---|---|---|---|
| G01 | Index-finger control | Cursor movement | Continuous | Index fingertip position; index-finger pose/state; supporting geometry beyond finger count; temporal movement characteristics | Control mode **ENABLED**; index finger presented as active pointing configuration using pose and movement rules, not finger-extension count alone; index fingertip mapped through smoothing to cursor coordinates | Move desktop cursor | Cursor gain/sensitivity mapping; smoothing window; dead zone; pose/movement discrimination rules; normalization reference and formula | May conflict with G03 during transition or similar finger layouts; cursor drift if smoothing is insufficient; must be distinguishable from static G02 pose | Candidate geometry/timing — to validate experimentally |
| G02 | Index + middle finger click pose | Left click | Discrete | Relative finger-state and landmark geometry for index and middle fingers; low-movement/static pose characteristics; explicit re-arm behavior | Control mode **ENABLED**; candidate click pose detected using pose characteristics with minimal movement; pose remains stable for debounce interval; gesture must break before re-arming | Execute one left mouse click | Pose geometry rules; debounce interval; re-arm break conditions; movement-inactivity threshold; normalization reference and formula | Must not rely on finger count alone; may be confused with G01/G03 without pose/movement discrimination; repeated clicks if re-arm logic is incorrect | Candidate geometry/timing — to validate experimentally |
| G03 | Two-finger vertical movement | Scrolling | Continuous | Two-finger configuration geometry; relative fingertip positions; sustained temporal vertical displacement; supporting pose checks beyond finger count | Control mode **ENABLED**; candidate two-finger configuration detected; sustained vertical movement exceeds experimentally determined threshold while configuration remains valid | Scroll up/down on the active desktop target | Two-finger configuration rules; vertical movement threshold; scroll speed mapping; direction polarity; smoothing; idle dead zone; normalization reference and formula | Must require sustained vertical movement, not pose alone; may resemble G01 repositioning; direction inversion risk if polarity is misconfigured | Candidate geometry/timing — to validate experimentally |
| G04 | Thumb-index distance | System-wide master volume | Continuous | Scale-normalized thumb-index distance; temporal change rate; supporting finger posture checks | Control mode **ENABLED**; thumb and index finger form candidate volume pose; normalized distance change maps to master volume increase/decrease; output clamped to 0–100% | Increase or decrease system-wide master volume | Baseline distance reference; sensitivity curve; rate-of-change limit; minimum change threshold; finger posture constraints; normalization reference and formula | May overlap with pinch-like motions; volume drift if threshold too low; requires OS-level audio-control mechanism beyond PyAutoGUI | Candidate geometry/timing — to validate experimentally |
| G05 | Open palm | Pause control mode | State / control | Finger extension pattern across relevant fingers; open-palm geometry; palm orientation within usable range | Control mode **ENABLED**; candidate open-palm pose detected with required temporal stability; valid detection transitions control mode to **PAUSED** | Transition **ENABLED** → **PAUSED**; suppress gesture-driven desktop actions | Finger-extension thresholds; palm openness criteria; stability duration; normalization reference and formula | May be triggered accidentally during transitions between other gestures; must take precedence over all other gesture outputs once validly entered | Candidate geometry/timing — to validate experimentally |

---

## 8. Gesture Discrimination Rules

G01, G02, and G03 **shall not rely only on finger-extension count**. Discrimination shall use both pose and temporal/movement characteristics.

### 8.1 Initial Design Intent

| Gesture | Design Intent |
|---|---|
| G01 | Index-finger cursor control using pointing pose plus movement-based cursor mapping |
| G02 | Click pose with minimal movement and explicit re-arm requirement before another click |
| G03 | Two-finger configuration plus sustained vertical movement; static two-finger pose alone is insufficient |

Exact geometric thresholds for each rule are **to be experimentally determined**.

### 8.2 Click Debounce vs Re-arm

For G02, debounce and re-arm are separate concepts:

| Concept | Purpose |
|---|---|
| Debounce | Prevent premature triggering while the click pose is becoming stable |
| Re-arm | Prevent a second click until the gesture breaks and becomes valid again |

A click gesture may trigger only once until the gesture breaks/re-arms. Holding the click pose continuously after a successful click shall not generate repeated clicks.

### 8.3 Hand Loss Behavior

When the hand is considered lost:

- The classifier shall not extrapolate gesture state from stale landmarks.
- Continuous gesture outputs (G01, G03, G04) shall stop.
- Exact hand-loss timeout or frame threshold is to be experimentally determined.

---

## 9. Gesture-to-Action Mapping Summary

| Gesture ID | Desktop Action | Control Mode Requirement | Requirement Link |
|---|---|---|---|
| G01 | Cursor movement | ENABLED | FR-10 |
| G02 | Left click | ENABLED | FR-11 |
| G03 | Scroll up/down | ENABLED | FR-12 |
| G04 | System-wide master volume increase/decrease | ENABLED | FR-13, FR-29 |
| G05 | Transition to **PAUSED** | ENABLED at time of detection | FR-14 |
| NO_GESTURE | No action | ENABLED or PAUSED | FR-26 |

Each gesture G01–G05 maps to exactly one primary desktop or control-mode action in the core scope.

---

## 10. Gesture State Categories

Gesture behavior shall be interpreted according to the following categories:

### 10.1 Continuous Gestures

Continuous gestures produce ongoing desktop output while the gesture condition remains active and valid.

| Characteristic | Description |
|---|---|
| Output behavior | Streamed or repeatedly updated action, such as cursor movement, scrolling, or volume adjustment |
| Temporal handling | Requires smoothing and rate control to avoid jitter or runaway output |
| Termination | Output shall stop when the gesture ends, tracking is lost, or control mode becomes **PAUSED** |
| Core examples | G01, G03, G04 |

### 10.2 Discrete Gestures

Discrete gestures produce a single bounded action when a trigger condition is satisfied.

| Characteristic | Description |
|---|---|
| Output behavior | One-shot action such as a mouse click |
| Temporal handling | Requires debouncing before firing and separate re-arm logic afterward |
| Termination | Must not auto-repeat unless the gesture breaks and is deliberately re-performed |
| Core example | G02 |

### 10.3 State / Control Gestures

State/control gestures change the operating mode of the system rather than performing a direct manipulative desktop action.

| Characteristic | Description |
|---|---|
| Output behavior | Changes control mode or suppresses gesture-driven command execution |
| Temporal handling | Requires clear enter conditions and highest precedence over other gesture outputs |
| Termination | While control mode is **PAUSED**, gesture-driven desktop actions remain suppressed until keyboard re-enable |
| Core example | G05 |

---

## 11. Ambiguity Risks and Discrimination Rules

Several gestures may produce similar landmark configurations or compete during natural hand movement. Implementation and validation shall explicitly address the following ambiguity risks:

### 11.1 Static Pose vs Movement

Some gestures are pose-driven (G02, G05) while others depend on movement (G01, G03, G04). Validation shall confirm that:

- Static poses do not unintentionally trigger movement-based actions.
- Movement intended for one gesture does not satisfy another gesture's trigger accidentally.
- G03 requires sustained vertical movement and not pose alone.

### 11.2 Finger Extension Overlap

G01, G02, and G03 may involve overlapping finger configurations. Validation shall confirm that:

- Discrimination uses pose and temporal/movement characteristics, not finger count alone.
- Transition frames between gestures do not produce spurious clicks or scroll events.

### 11.3 Distance-Based Gesture Overlap

G04 uses thumb-index distance, which may resemble pinch or partial closure gestures used during transitions. Validation shall confirm that:

- Volume control activates only under the intended thumb-index posture.
- Small unintentional pinch variation does not cause volume drift.

### 11.4 Open Palm vs Active Control Poses

G05 may be accidentally detected during natural hand repositioning before or after other gestures. Validation shall confirm that:

- Open-palm detection requires sufficient stability and finger-extension consensus.
- G05 takes precedence over all other gesture outputs once validly entered.

### 11.5 Hand Loss and Re-entry

Temporary loss of tracking may cause misclassification on reacquisition. Validation shall confirm that:

- No burst of clicks, scroll events, or volume changes occurs immediately after tracking resumes.
- Continuous actions resume only under explicit valid gesture conditions.
- No stale-landmark extrapolation occurs during or after hand loss.

### 11.6 Idle Hand Presence

Presence of a tracked hand without a valid G01–G05 match shall classify as **NO_GESTURE** and produce no desktop action.

---

## 12. Gesture Validation Strategy

Each candidate gesture shall be tested using actual MediaPipe landmark data before its final numeric definition is frozen.

### 12.1 Validation Workflow

1. Collect labeled prototype sessions for each candidate gesture, **NO_GESTURE**, and common non-target poses.
2. Record landmark streams, derived features, and proposed trigger outcomes.
3. Evaluate recognition quality, stability, and accidental activation rates.
4. Adjust candidate parameters using scale-normalized thresholds where possible.
5. Re-test until validation criteria are met or the gesture definition is revised.
6. Document final frozen numeric parameters and link them to requirement and test traceability records.

### 12.2 Validation Criteria

| Criterion | Description |
|---|---|
| Recognizability | Intended gesture can be detected reliably when deliberately performed |
| Stability | Gesture condition remains consistent enough for its interaction type without excessive flicker |
| Low accidental activation | Non-target poses, idle hand positions, and transition movements do not trigger the action frequently |
| Distinguishability | Gesture can be separated from the other core gestures in the set |
| Ease of execution | Gesture can be performed comfortably by the intended user without unnatural contortions |
| Robustness | Gesture remains usable within an experimentally defined usable orientation and distance range |

### 12.3 Required Robustness Validation Cases

Validation shall explicitly include test cases for:

| Case | Validation Focus |
|---|---|
| Inter-gesture transitions | Spurious activations while moving between G01, G02, G03, G04, and G05 |
| Hand rotation | Performance within experimentally defined usable orientation range |
| Camera distance | Stable recognition across expected near/far hand distances |
| Temporary hand loss and reacquisition | No stale extrapolation, no command bursts on re-entry |
| Sustained continuous gestures / fatigue | Stable output during extended G01, G03, and G04 use |
| Multiple users | Optional if time permits; assess generalization of candidate thresholds |

### 12.4 Validation Outputs

Validation shall produce evidence suitable for later documentation updates, including:

- Accepted or revised pose and movement rules
- Accepted normalization method and formulas
- Stability, debounce, and re-arm settings
- Known failure cases and mitigation rules
- Final validation status change from **To validate experimentally** to **Validated** or **Rejected/Redefined**

---

## 13. Per-Gesture Validation Notes

### G01 — Index-Finger Control

| Item | Candidate Validation Focus |
|---|---|
| Primary features | Index fingertip position, index pose/state, movement characteristics, scale normalization |
| Key risks | Cursor drift, jitter, confusion with G03 or transition poses |
| Exit criteria | Stable cursor mapping with acceptable jitter and low accidental activation during **NO_GESTURE** and non-cursor poses |

### G02 — Index + Middle Finger Click Pose

| Item | Candidate Validation Focus |
|---|---|
| Primary features | Pose geometry, minimal movement requirement, debounce, re-arm break conditions |
| Key risks | Duplicate clicks, missed clicks, confusion with G01/G03 when using finger count alone |
| Exit criteria | Reliable single-click behavior with correct re-arm separation and measured false positives/negatives |

### G03 — Two-Finger Vertical Movement

| Item | Candidate Validation Focus |
|---|---|
| Primary features | Two-finger configuration geometry, sustained vertical displacement, direction mapping |
| Key risks | Unintended scroll from static two-finger pose or vertical hand repositioning |
| Exit criteria | Directionally correct scrolling only when sustained movement criteria are met |

### G04 — Thumb-Index Distance

| Item | Candidate Validation Focus |
|---|---|
| Primary features | Scale-normalized thumb-index distance, change-rate mapping, posture gating, 0–100% clamp behavior |
| Key risks | Volume drift, overlap with pinch-like motions, sensitivity at varying hand distances |
| Exit criteria | Predictable system-wide master volume change with low unintended drift and clear directionality |

### G05 — Open Palm

| Item | Candidate Validation Focus |
|---|---|
| Primary features | Finger extension consensus, palm openness, stability duration, precedence behavior |
| Key risks | Accidental pause during gesture transitions |
| Exit criteria | Reliable **ENABLED** → **PAUSED** transition with keyboard-only re-enable and highest precedence over other gestures |

---

## 14. Design Decisions

The following gesture-related decisions are frozen and traceable to `docs/requirements.md` Section 16.

| Decision ID | Topic | Frozen Decision |
|---|---|---|
| DD-03 | Pause semantics | G05 transitions **ENABLED** → **PAUSED**; keyboard hotkey re-enables; no automatic timeout |
| DD-04 | Idle state | **NO_GESTURE** is first-class and produces no desktop action |
| DD-07 | Gesture precedence | State/control > discrete > continuous; G05 highest |
| DD-08 | G01/G02/G03 discrimination | Pose plus temporal/movement rules; not finger-extension count alone |
| DD-09 | Click re-arm | Debounce and re-arm are separate; one click per arming cycle |
| DD-10 | Volume | System-wide master volume; separate OS audio-control mechanism; clamp 0–100% |
| DD-12 | Normalization | Scale-normalized/relative features where appropriate; exact formulas experimentally determined |

Numeric thresholds associated with these decisions remain **to be experimentally determined**.

---

## 15. Optional Future ML Enhancement Note

The core system shall use rule-based classification over landmark-derived features. An optional later ML-based classifier may be evaluated separately as deferred future work, but **no gesture in this document depends on ML training for core operation or initial validation**.

If optional ML enhancement is explored later, this specification shall remain the baseline for comparison against rule-based behavior.

---

## 16. Known Limitations

| Limitation | Treatment |
|---|---|
| Security-sensitive contexts | Synthetic-input behavior may be restricted by the OS or application context; cross-platform security-context detection is not implemented |
| Multi-monitor behavior | Outside core V1 scope unless explicitly added later |
| Numeric thresholds | Not frozen in this document; experimental validation required |

---

## 17. Document Control Notes

- Category-level gesture behavior and design decisions in this document are reviewed and finalized.
- Numeric thresholds, stability durations, movement sensitivities, and normalization formulas are intentionally omitted pending experimental measurement.
- Final frozen numeric gesture parameters shall be recorded in a later revision after prototype validation.
- Changes that alter gesture meaning, add gestures, or change core action mapping require review before implementation freeze.
