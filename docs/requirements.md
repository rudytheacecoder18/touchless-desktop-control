# Engineering Requirements Specification

## AI-Powered Touchless Desktop Control System Using Computer Vision for Real-Time Human-Computer Interaction

| Document | Value |
|---|---|
| Document ID | REQ-SPEC-001 |
| Version | 1.0 |
| Status | Reviewed — Phase 0 Specification (numeric thresholds experimentally determined) |
| Last Updated | 2026-08-18 |

---

## 1. Project Identification

| Field | Value |
|---|---|
| Project Name | AI-Powered Touchless Desktop Control System Using Computer Vision for Real-Time Human-Computer Interaction |
| Project Type | Real-time computer-vision desktop interaction system |
| Primary Input | Standard laptop webcam |
| Primary Output | OS-level desktop control commands (cursor, click, scroll, volume, pause) |
| Classification | Core system — rule-based gesture recognition; optional future ML enhancement |

---

## 2. Purpose

This system shall enable a user to control selected desktop interactions through predefined hand gestures captured by a standard laptop webcam, without requiring physical contact with a mouse, keyboard, or specialized hardware.

The purpose is to provide a touchless human-computer interaction channel that is responsive, distinguishable, and safe to pause or exit, while remaining implementable using hand landmarks, geometric/temporal features, and a rule-based gesture classifier.

---

## 3. Problem Statement

Traditional desktop interaction depends on physical input devices. Users may require or prefer touchless control in situations where hands are occupied, surfaces are unavailable, or direct device contact is undesirable.

Existing touchless approaches often depend on specialized hardware, trained models, or broad gesture vocabularies that increase complexity and reduce reliability on commodity hardware.

This project addresses the need for a focused, webcam-only desktop control system that:

- Uses real-time hand tracking from a standard laptop webcam.
- Maps a small, predefined set of gestures to essential desktop actions.
- Applies temporal stability, debouncing, and re-arm logic to reduce accidental commands.
- Supports an explicit idle classifier state when no gesture is active.
- Can be validated experimentally before final numeric gesture thresholds are frozen.

---

## 4. Scope

### 4.1 In Scope

The core system shall include:

1. Webcam-based real-time frame acquisition.
2. Detection of a user's hand.
3. Extraction of hand landmarks.
4. Feature extraction from landmarks.
5. Recognition of predefined hand gestures and an explicit no-gesture state.
6. Cursor movement.
7. Left-click interaction.
8. Scrolling.
9. System-wide master volume control.
10. Pause control mode via gesture and keyboard.
11. Temporal stability handling.
12. Prevention of accidental/repeated commands.
13. Safe system exit.
14. Performance measurement.

### 4.2 Scope Classification

| Category | Description |
|---|---|
| Mandatory core functionality | Frame acquisition, hand detection, landmark extraction, feature extraction, gesture recognition, command mapping, control-mode management, and the five desktop control actions (cursor, click, scroll, volume, pause) |
| Quality and robustness requirements | Real-time operation, latency control, cursor stability, false-positive prevention, recovery from temporary hand loss, and safe termination |
| Optional future ML enhancement | A later classifier based on Scikit-learn or similar ML tooling; deferred and not required for the initial core system |

### 4.3 Core V1 Limitations

| Item | Scope Treatment |
|---|---|
| Multi-monitor behavior | Outside core V1 scope unless explicitly added later |
| Security-context detection | Not implemented; synthetic-input limitations documented as known risk |
| Numeric performance thresholds | Experimentally determined; not frozen in this specification |

---

## 5. Objectives

| ID | Objective |
|---|---|
| OBJ-01 | Enable touchless control of cursor movement using a predefined hand gesture. |
| OBJ-02 | Enable touchless left-click interaction using a predefined hand gesture. |
| OBJ-03 | Enable touchless scrolling using a predefined hand gesture. |
| OBJ-04 | Enable touchless system-wide master volume control using a predefined hand gesture. |
| OBJ-05 | Provide a PAUSED control mode to stop gesture-driven desktop actions safely. |
| OBJ-06 | Maintain sufficient real-time responsiveness for practical desktop interaction. |
| OBJ-07 | Reduce accidental or repeated command execution through temporal stability, debouncing, and re-arm behavior. |
| OBJ-08 | Support experimental calibration and validation of gesture definitions before final numeric thresholds are frozen. |
| OBJ-09 | Measure runtime performance to support later threshold and quality tuning. |

---

## 6. Intended Users

| User Group | Description | Primary Need |
|---|---|---|
| Primary user | Individual operating a laptop/desktop in a typical personal or workstation environment | Touchless control of common desktop actions using hand gestures |
| Developer/operator | Person running, calibrating, testing, and maintaining the system | Observable behavior, safe pause/exit, measurable performance |
| Evaluator | Person validating gesture usability and recognition quality during experiments | Traceable requirements, testable criteria, recorded evidence |

The system is intended for single-user, single-hand interaction in a desktop setting. Multi-hand command generation is out of scope; if multiple hands appear, one primary hand is selected deterministically.

---

## 7. System Overview

The intended processing pipeline is:

```
Laptop Webcam
    ↓
Frame Acquisition
    ↓
Hand Detection
    ↓
Primary Hand Selection (if multiple hands detected)
    ↓
21 Hand Landmarks
    ↓
Feature Extraction
    ↓
Gesture Recognition (G01–G05 or NO_GESTURE)
    ↓
Temporal Stability / Smoothing / Debouncing / Re-arm
    ↓
Gesture Precedence Resolution
    ↓
Command Mapping (only when control mode is ENABLED)
    ↓
Desktop Control
```

### 7.1 Control Mode States

| State | Meaning |
|---|---|
| ENABLED | Gesture-driven desktop commands are permitted after successful initialization |
| PAUSED | Gesture-driven desktop commands are suppressed; keyboard re-enable required |

Control mode becomes **ENABLED** after successful system initialization. A dedicated keyboard hotkey toggles between **ENABLED** and **PAUSED**. The exact key combination is an implementation detail.

G05 is the pause gesture and transitions control mode from **ENABLED** to **PAUSED**. Re-enable is performed only through the dedicated keyboard hotkey. Automatic timeout reactivation shall not be used.

### 7.2 Classifier Output States

The gesture classifier shall support the following first-class outputs:

| Output | Meaning |
|---|---|
| G01 | Cursor movement gesture |
| G02 | Left-click gesture |
| G03 | Scroll gesture |
| G04 | Volume gesture |
| G05 | Pause gesture |
| NO_GESTURE | Hand may be present, but no mapped gesture is active |

A detected hand does not imply that one of G01–G05 must be active. **NO_GESTURE** produces no desktop action.

### 7.3 Processing Stages

| Stage | Responsibility |
|---|---|
| Frame Acquisition | Capture live webcam frames at runtime |
| Hand Detection | Detect presence of one or more hands in the frame |
| Primary Hand Selection | Select one control hand deterministically when multiple hands are detected |
| 21 Hand Landmarks | Obtain standardized hand landmark coordinates for the primary hand |
| Feature Extraction | Derive finger states, normalized distances, angles, and temporal movement features |
| Gesture Recognition | Classify the current frame into G01–G05 or NO_GESTURE using rule-based logic |
| Temporal Stability / Smoothing / Debouncing / Re-arm | Stabilize continuous outputs and govern discrete trigger behavior |
| Gesture Precedence Resolution | Apply category-level precedence before command mapping |
| Command Mapping | Translate recognized gestures into desktop actions when control mode is ENABLED |
| Desktop Control | Execute OS-level cursor, click, scroll, volume, and pause actions |

### 7.4 Gesture Precedence

When multiple gesture interpretations could apply within the same processing cycle, category-level precedence is frozen as:

**State/control gestures > discrete gestures > continuous gestures**

G05 therefore has highest precedence. Exact numeric tie-break thresholds remain experimentally determined.

### 7.5 Architectural Intent

The system shall be modular enough to separate vision input, gesture interpretation, desktop command execution, and utility/support logic. Detailed module design is outside this document, but requirements below shall remain mappable to implementation modules and tests.

---

## 8. Functional Requirements

### 8.1 Vision and Input

| ID | Requirement | Priority | Testability |
|---|---|---|---|
| FR-01 | The system shall acquire live video frames from a standard laptop webcam during operation. | Mandatory | Verify frame stream starts and continues while the system is active |
| FR-02 | The system shall detect the presence of at least one user hand in the camera view during operation. | Mandatory | Verify hand-present vs hand-absent states using recorded or live input |
| FR-03 | The system shall extract 21 hand landmarks for the selected primary hand using the selected hand-tracking component. | Mandatory | Verify landmark output structure and availability when a hand is detected |
| FR-04 | The system shall derive geometric and temporal features from landmark data, including finger states, relative landmark positions, scale-normalized distances, angles, and movement over time. | Mandatory | Inspect feature outputs for known landmark inputs |
| FR-05 | The system shall operate on single-hand control in the core scope; if multiple hands are detected, it shall deterministically select the primary hand using the largest detected hand or bounding-box area, and other detected hands shall not generate commands. | Mandatory | Verify primary-hand selection and suppression of non-primary hands |

### 8.2 Gesture Recognition and Control Mode

| ID | Requirement | Priority | Testability |
|---|---|---|---|
| FR-06 | The system shall recognize predefined candidate gestures G01–G05 and the explicit classifier state NO_GESTURE using rule-based logic over extracted landmark features. | Mandatory | Verify expected classification labels under controlled test input |
| FR-07 | The system shall not require machine-learning model training for core gesture recognition. | Mandatory | Verify classifier behavior is rule-based and does not depend on a trained model artifact |
| FR-08 | The system shall support experimental calibration of gesture thresholds and stability parameters before final numeric gesture thresholds are frozen. | Mandatory | Verify configuration or calibration workflow can adjust candidate parameters without code redesign |
| FR-09 | The system shall distinguish continuous gestures, discrete gestures, and state/control gestures according to the gesture specification. | Mandatory | Verify gesture category behavior matches specification for each mapped gesture |
| FR-24 | The system shall enter control mode **ENABLED** after successful initialization. | Mandatory | Verify initial control-mode state after startup |
| FR-25 | The system shall provide a dedicated keyboard hotkey to toggle control mode between **ENABLED** and **PAUSED**; the exact key combination may remain an implementation detail. | Mandatory | Verify hotkey toggling in both directions |
| FR-26 | When classifier output is **NO_GESTURE**, the system shall produce no desktop action. | Mandatory | Verify idle-hand frames produce no command output |
| FR-27 | When control mode is **PAUSED**, the system shall suppress all gesture-driven desktop commands regardless of recognized gesture except the G05 transition rule defined for entering PAUSED from ENABLED. | Mandatory | Verify no cursor/click/scroll/volume output while PAUSED |
| FR-28 | The system shall apply category-level gesture precedence as: state/control gestures > discrete gestures > continuous gestures. | Mandatory | Verify precedence under conflicting interpretation test cases |

### 8.3 Desktop Control Actions

| ID | Requirement | Priority | Testability |
|---|---|---|---|
| FR-10 | When G01 is active, control mode is **ENABLED**, and tracking is valid, the system shall move the desktop cursor based on index-fingertip-driven input. | Mandatory | Verify cursor position changes in response to recognized cursor gesture |
| FR-11 | When G02 is recognized, control mode is **ENABLED**, and the click gesture is re-armed, the system shall execute a single left mouse click. | Mandatory | Verify one click event per valid discrete trigger and re-arm behavior |
| FR-12 | When G03 is active and control mode is **ENABLED**, the system shall scroll the desktop up or down based on recognized sustained vertical movement. | Mandatory | Verify scroll direction and activity under recognized scroll gesture |
| FR-13 | When G04 is active and control mode is **ENABLED**, the system shall increase or decrease system-wide master volume based on recognized thumb-index distance change. | Mandatory | Verify volume changes in the expected direction during gesture execution |
| FR-14 | When G05 is recognized while control mode is **ENABLED**, the system shall transition control mode to **PAUSED** and suppress further gesture-driven desktop actions until re-enabled by keyboard hotkey. | Mandatory | Verify ENABLED → PAUSED transition and command suppression |
| FR-15 | The system shall map each recognized gesture G01–G05 to exactly one primary desktop action as defined in the gesture specification. | Mandatory | Verify one-to-one mapping for core gestures |
| FR-29 | The system shall clamp system-wide master volume output to the range 0–100%. | Mandatory | Verify volume never exceeds defined bounds |
| FR-30 | Volume rate-of-change limits shall be supported and are to be experimentally determined. | Mandatory | Verify rate limiting behavior once calibrated |

### 8.4 Temporal Control and Safety

| ID | Requirement | Priority | Testability |
|---|---|---|---|
| FR-16 | The system shall apply temporal stability, smoothing, and debouncing to continuous and discrete control outputs as appropriate to each gesture type. | Mandatory | Verify repeated command suppression and stabilized continuous output |
| FR-17 | The system shall prevent accidental and repeated command execution caused by brief landmark fluctuations or transient misclassification. | Mandatory | Inject noisy landmark sequences and verify command suppression |
| FR-18 | The system shall provide a dedicated keyboard hotkey as the guaranteed safe application exit mechanism; exit shall not depend on gesture recognition. | Mandatory | Verify exit from ENABLED and PAUSED states via keyboard hotkey |
| FR-19 | When the hand is temporarily not detected, the system shall avoid issuing new desktop commands until valid hand tracking resumes or control mode is **PAUSED**. | Mandatory | Verify no new commands during hand-loss intervals |
| FR-20 | When the hand is considered lost, the system shall not extrapolate desktop control from stale landmarks, and continuous outputs shall stop; exact hand-loss timeout or frame threshold is to be experimentally determined. | Mandatory | Verify stop behavior during tracking interruption |
| FR-31 | For G02, debounce and re-arm shall be treated as separate concepts; a click may trigger only once until the gesture breaks and re-arms. | Mandatory | Verify no repeated click while pose remains continuously valid |

### 8.5 Measurement and Optional Enhancement Support

| ID | Requirement | Priority | Testability |
|---|---|---|---|
| FR-21 | The system shall measure runtime performance data needed for experimental evaluation, including at minimum frame processing rate and interaction latency indicators. | Mandatory | Verify performance metrics are captured during operation |
| FR-22 | The system shall support recording or exporting experiment results sufficient for later analysis. | Mandatory | Verify result artifacts can be produced from test runs |
| FR-23 | The system may support an optional later ML-based gesture classifier using Scikit-learn or equivalent tooling, but this shall not be required for core operation and remains deferred future work. | Optional | Verify core system functions with ML disabled or absent |

---

## 9. Non-Functional Requirements

### 9.1 Performance and Responsiveness

| ID | Requirement | Priority | Measurement Approach |
|---|---|---|---|
| NFR-01 | The system shall operate in real time during normal use on the intended development/target machine class. | Mandatory | Measure sustained processing over representative sessions |
| NFR-02 | The system shall maintain an acceptable frame processing rate for interactive control; exact minimum FPS is to be experimentally determined. | Mandatory | Record and evaluate FPS under typical operating conditions |
| NFR-03 | The system shall introduce low interaction latency between gesture intent and desktop response; exact maximum latency is to be experimentally determined. | Mandatory | Measure end-to-end latency for each gesture class |
| NFR-04 | The system shall provide acceptable cursor stability with minimal perceptible jitter during continuous cursor control; exact jitter limits are to be experimentally determined. | Mandatory | Observe cursor stability metrics and user evaluation |

### 9.2 Recognition Quality

| ID | Requirement | Priority | Measurement Approach |
|---|---|---|---|
| NFR-05 | The system shall achieve gesture recognition behavior that is sufficient for practical use; exact accuracy targets are to be experimentally determined. | Mandatory | Measure recognition outcomes against labeled test sessions |
| NFR-06 | The system shall minimize false-positive activations for discrete and state/control gestures. | Mandatory | Count unintended activations during non-target gestures and idle periods |
| NFR-07 | The system shall measure false-negative events for each core gesture during validation. | Mandatory | Count missed intended activations during labeled test sessions |
| NFR-08 | Gesture thresholds shall use scale-normalized or relative features where appropriate; exact landmark pairs, reference frames, and normalization formulas are to be experimentally determined. | Mandatory | Review calibration method and feature normalization approach |

### 9.3 Robustness

| ID | Requirement | Priority | Measurement Approach |
|---|---|---|---|
| NFR-09 | The system shall remain operable during moderate lighting variation typical of indoor laptop use. | Mandatory | Test under multiple indoor lighting conditions |
| NFR-10 | The system shall recover gracefully from temporary hand disappearance without unsafe command bursts. | Mandatory | Simulate hand occlusion/loss and observe command behavior |
| NFR-11 | The system shall maintain acceptable performance within an experimentally defined usable orientation range; unrestricted rotation robustness is not promised. | Mandatory | Evaluate recognition stability across orientation samples inside and outside usable range |
| NFR-12 | The system shall avoid uncontrolled repeated desktop actions after reacquisition of hand tracking. | Mandatory | Test stop/restart cycles after tracking loss |
| NFR-20 | Validation shall explicitly include inter-gesture transitions, hand rotation, camera distance variation, temporary hand loss and reacquisition, sustained continuous gestures/fatigue, and multiple users if time permits. | Mandatory | Execute defined robustness validation suite |

### 9.4 Usability, Reliability, and Maintainability

| ID | Requirement | Priority | Measurement Approach |
|---|---|---|---|
| NFR-13 | The system shall be usable by the intended single-user desktop operator without specialized hardware setup. | Mandatory | Structured usability review during prototype testing |
| NFR-14 | The system shall behave reliably across repeated runs on the same machine configuration. | Mandatory | Repeat test sessions and compare outcomes |
| NFR-15 | The system shall be maintainable through modular separation of vision, gesture logic, control execution, and utilities. | Mandatory | Architecture/code review against module boundaries |
| NFR-16 | Gesture and control parameters should be adjustable without broad system redesign. | Desirable | Verify parameter update workflow |
| NFR-17 | The system shall support safe termination at all times during operation via the dedicated keyboard exit hotkey. | Mandatory | Verify termination from ENABLED and PAUSED states |

### 9.5 Compatibility and Known Limitations

| ID | Requirement | Priority | Measurement Approach |
|---|---|---|---|
| NFR-18 | The system shall be compatible with the intended desktop environment and OS-level desktop-control interfaces selected for implementation. | Mandatory | Verify command execution on target OS/desktop setup |
| NFR-19 | The core system shall run using the agreed initial technology stack without requiring optional ML components. | Mandatory | Verify operation with core dependencies only |
| NFR-21 | The system shall document synthetic-input behavior in security-sensitive contexts as a known limitation/risk; cross-platform security-context detection shall not be implemented in the core system. | Mandatory | Review limitation documentation and observed behavior in restricted contexts |

---

## 10. Hardware Requirements

| ID | Requirement |
|---|---|
| HW-01 | A standard laptop webcam shall be sufficient for core system operation. |
| HW-02 | The system shall not require gloves, wearable sensors, depth cameras, or dedicated motion sensors. |
| HW-03 | The target machine shall provide sufficient compute resources to perform real-time webcam capture and hand landmark processing; exact minimum specification is to be determined experimentally. |
| HW-04 | The camera field of view shall allow the user's control hand to remain visible within the workspace used during operation. |

---

## 11. Software Requirements

### 11.1 Core Runtime Stack

| Component | Role | Requirement |
|---|---|---|
| Python | Application runtime | Required for core system |
| OpenCV | Frame acquisition and image handling | Required for core system |
| MediaPipe | Hand detection and 21-landmark extraction | Required for core system |
| NumPy | Numerical operations and feature computation | Required for core system |
| PyAutoGUI or appropriate OS-level desktop-control interface | Cursor, click, and scroll execution | Required for core system |
| Separate OS-level audio-control mechanism/library | System-wide master volume control | Required for core system; PyAutoGUI alone is not sufficient for volume control |

The specific OS-level audio-control mechanism/library shall be selected during architecture design.

### 11.2 Analysis and Visualization Stack

| Component | Role | Requirement |
|---|---|---|
| Pandas | Experiment and result analysis | Required for measurement/analysis workflows |
| Matplotlib | Visualization of experiment/performance results | Required for measurement/analysis workflows |
| Scikit-learn | Optional later ML classifier enhancement | Optional; deferred future work |

### 11.3 Software Constraints

| ID | Requirement |
|---|---|
| SW-01 | The core system shall not depend on machine-learning training artifacts. |
| SW-02 | The first implementation shall use hand landmarks plus geometric/temporal features and a rule-based gesture classifier. |
| SW-03 | Optional ML tooling shall remain isolated from mandatory core behavior. |
| SW-04 | Core volume control shall target system-wide master volume and shall not rely on PyAutoGUI alone. |

---

## 12. Environmental Assumptions

| ID | Assumption |
|---|---|
| ENV-01 | The system is used indoors or in otherwise typical laptop operating environments. |
| ENV-01A | Lighting may vary moderately but remains sufficient for webcam-based hand visibility. |
| ENV-02 | The user operates from a relatively fixed position facing the laptop camera. |
| ENV-03 | Only one hand is used for control at a time in the core scope. |
| ENV-04 | The desktop environment permits OS-level injection of cursor, click, scroll, and volume commands through the selected control interfaces. |
| ENV-05 | The user has permission to run the application and allow webcam access on the target machine. |
| ENV-06 | Background motion and clutter may exist but should not dominate the camera view during control use. |
| ENV-07 | Core V1 operation assumes a single-monitor or otherwise undifferentiated desktop-control context unless multi-monitor support is explicitly added later. |

---

## 13. Constraints

| ID | Constraint |
|---|---|
| CON-01 | The core scope is limited to the five predefined desktop control capabilities: cursor movement, left click, scrolling, system-wide master volume control, and pause. |
| CON-02 | Gesture geometric and temporal parameters remain subject to experimental validation; numeric thresholds are not frozen in this specification. |
| CON-03 | Numerical performance thresholds shall not be treated as final until supported by measured results. |
| CON-04 | The initial classifier shall be rule-based and shall not require model training. |
| CON-05 | Implementation shall use a standard laptop webcam only. |
| CON-06 | Single-hand command generation is assumed; multi-hand detection is handled by primary-hand selection only. |
| CON-07 | The system shall not require arbitrary user-defined gesture customization in the core scope. |
| CON-08 | Re-enable from **PAUSED** shall occur only through keyboard hotkey; automatic timeout reactivation is prohibited. |
| CON-09 | Safe application exit shall not depend on gesture recognition. |

---

## 14. Out-of-Scope Features

The following are explicitly out of scope for the core system unless later approved through a formal scope change:

| Item | Reason |
|---|---|
| Voice control | Not part of agreed interaction model |
| Facial recognition | Not required for hand-based desktop control |
| Multi-hand command generation | Core scope uses single primary hand only |
| Mobile device control | Target platform is desktop/laptop |
| AR/VR interaction | Not part of agreed desktop control scope |
| IoT or remote device control | Not part of current project intent |
| Specialized hardware such as gloves, wearables, depth cameras, or motion sensors | Core design assumes standard webcam only |
| Full operating-system replacement or shell takeover | System augments desktop control, not replaces OS |
| Arbitrary gesture customization by end users | Core scope uses predefined candidate gestures |
| Large-scale deep-learning training | Core system must not depend on ML training |
| Additional desktop features beyond cursor, click, scroll, volume, and pause | Would expand agreed core scope |
| Remote/network-based control of other machines | Not part of current project intent |
| Keyboard text entry via gesture | Not in agreed core scope |
| Multi-monitor-specific behavior in core V1 | Deferred unless explicitly added later |
| Cross-platform security-context detection | Documented as known limitation instead |

---

## 15. Failure and Error Handling Requirements

| ID | Requirement |
|---|---|
| ERR-01 | If webcam access fails or is unavailable, the system shall not attempt desktop control and shall report the failure clearly to the operator. |
| ERR-02 | If hand tracking fails persistently beyond a defined threshold, the system shall stop issuing new desktop commands and shall remain in a safe non-destructive state. |
| ERR-03 | If a desktop-control command cannot be executed by the OS interface, the system shall log or report the error without entering an uncontrolled retry loop. |
| ERR-04 | If landmark data is incomplete or invalid for the current frame, the system shall skip command generation for that frame rather than act on partial data. |
| ERR-05 | If conflicting gesture interpretations arise, the system shall apply frozen category-level precedence rather than executing competing actions simultaneously. |
| ERR-06 | If G05 is recognized while control mode is **ENABLED**, the system shall immediately transition to **PAUSED** and suspend gesture-driven desktop actions. |
| ERR-07 | On system shutdown or exit, the system shall release webcam resources and ensure no lingering automated input continues. |
| ERR-08 | Performance measurement and logging failures shall not cause unsafe desktop command behavior. |
| ERR-09 | If required OS permissions for synthetic desktop input are missing or denied, the system shall not attempt unsafe command injection and shall report the permission failure clearly to the operator. |
| ERR-10 | If the dedicated keyboard exit hotkey is invoked, the system shall terminate safely regardless of current gesture or tracking state. |

---

## 16. Design Decisions

The following decisions are frozen for Phase 0 specification purposes. Numeric parameters referenced below remain experimentally determined unless explicitly stated otherwise.

| Decision ID | Topic | Frozen Decision | Related Requirements |
|---|---|---|---|
| DD-01 | Control mode initialization | Control mode becomes **ENABLED** after successful system initialization | FR-24 |
| DD-02 | Control mode toggle | Dedicated keyboard hotkey toggles **ENABLED** ↔ **PAUSED** | FR-25, FR-27 |
| DD-03 | Pause semantics | Use **PAUSED** consistently; G05 transitions **ENABLED** → **PAUSED**; keyboard hotkey re-enables; no automatic timeout reactivation | FR-14, FR-27, CON-08 |
| DD-04 | Idle classifier state | **NO_GESTURE** is a first-class classifier output and produces no desktop action | FR-06, FR-26 |
| DD-05 | Multi-hand behavior | Select primary hand by largest detected hand/bounding-box area; other hands generate no commands | FR-05 |
| DD-06 | Temporary hand loss | Do not extrapolate from stale landmarks; stop continuous outputs when hand is considered lost; timeout/frame threshold experimentally determined | FR-19, FR-20 |
| DD-07 | Gesture precedence | State/control > discrete > continuous; G05 highest precedence | FR-28, ERR-05 |
| DD-08 | G01/G02/G03 discrimination | Must use pose and temporal/movement characteristics, not finger-extension count alone | See `docs/gesture_specification.md` |
| DD-09 | Click re-arm | Debounce and re-arm are separate; one click per arming cycle until gesture breaks | FR-31 |
| DD-10 | Volume scope and interface | System-wide master volume via separate OS-level audio-control mechanism; output clamped 0–100%; rate limits experimentally determined | FR-13, FR-29, FR-30, SW-04 |
| DD-11 | Safe exit | Dedicated keyboard hotkey is guaranteed exit path; exit does not depend on gestures | FR-18, ERR-10, CON-09 |
| DD-12 | Normalization | Scale-normalized/relative features required where appropriate; exact formulas experimentally determined | NFR-08 |
| DD-13 | Multi-monitor | Outside core V1 scope unless explicitly added later | ENV-07, Section 4.3 |
| DD-14 | Security-sensitive contexts | No cross-platform security-context detection; document synthetic-input limitation/risk | NFR-21 |
| DD-15 | Optional ML classifier | Deferred future work; not part of core delivery | FR-23, SW-03 |

---

## 17. Requirement Traceability

The table below maps requirements to future implementation modules, test cases, and evidence. Module and test identifiers are placeholders to be populated during Phase 1 implementation and test planning.

| Requirement ID | Requirement Summary | Planned Module | Planned Test Case | Evidence / Result |
|---|---|---|---|---|
| FR-01 | Webcam frame acquisition | `vision` | TC-VISION-01 | Frame stream log |
| FR-02 | Hand detection | `vision` | TC-VISION-02 | Hand presence detection record |
| FR-03 | 21 landmark extraction | `vision` | TC-VISION-03 | Landmark output sample |
| FR-04 | Feature extraction | `gestures` | TC-GEST-01 | Feature dump / unit test |
| FR-05 | Primary-hand selection | `vision`, `gestures` | TC-GEST-02 | Multi-hand selection test |
| FR-06 | Rule-based gesture + NO_GESTURE recognition | `gestures` | TC-GEST-03 | Classification test set |
| FR-07 | No ML training dependency | `gestures` | TC-GEST-04 | Core-runtime verification |
| FR-08 | Experimental calibration support | `gestures`, `utils` | TC-GEST-05 | Calibration workflow record |
| FR-09 | Gesture category support | `gestures` | TC-GEST-06 | Category behavior test |
| FR-10 | Cursor movement | `controls` | TC-CTRL-01 | Cursor movement log |
| FR-11 | Left click with re-arm | `controls`, `gestures` | TC-CTRL-02 | Click event verification |
| FR-12 | Scrolling | `controls` | TC-CTRL-03 | Scroll action verification |
| FR-13 | System-wide master volume | `controls` | TC-CTRL-04 | Volume change verification |
| FR-14 | G05 pause to PAUSED | `controls`, `gestures` | TC-CTRL-05 | Pause state verification |
| FR-15 | One-to-one gesture mapping | `gestures`, `controls` | TC-GEST-07 | Mapping consistency test |
| FR-16 | Stability/smoothing/debouncing | `gestures`, `utils` | TC-GEST-08 | Temporal behavior test |
| FR-17 | Accidental command prevention | `gestures`, `utils` | TC-GEST-09 | Noise injection test |
| FR-18 | Keyboard safe exit | `controls`, `utils` | TC-SAFE-01 | Shutdown test |
| FR-19 | Hand-loss command suppression | `gestures`, `controls` | TC-SAFE-02 | Hand occlusion test |
| FR-20 | No stale-landmark extrapolation | `controls`, `gestures` | TC-SAFE-03 | Tracking interruption test |
| FR-21 | Performance measurement | `utils`, `experiments` | TC-PERF-01 | Performance metrics output |
| FR-22 | Experiment result export | `experiments`, `results` | TC-PERF-02 | Result artifact |
| FR-23 | Optional ML enhancement | `gestures` (optional) | TC-ML-01 | Optional ML validation |
| FR-24 | Initial ENABLED state | `utils` | TC-MODE-01 | Startup state check |
| FR-25 | Keyboard ENABLED/PAUSED toggle | `utils` | TC-MODE-02 | Hotkey toggle test |
| FR-26 | NO_GESTURE produces no action | `gestures` | TC-GEST-14 | Idle-hand test |
| FR-27 | Suppress commands while PAUSED | `controls`, `utils` | TC-MODE-03 | Paused suppression test |
| FR-28 | Gesture precedence | `gestures` | TC-GEST-15 | Precedence conflict test |
| FR-29 | Volume clamp 0–100% | `controls` | TC-CTRL-06 | Volume bounds test |
| FR-30 | Volume rate limiting | `controls` | TC-CTRL-07 | Rate limit test |
| FR-31 | Click debounce vs re-arm | `gestures` | TC-GEST-16 | Re-arm behavior test |
| NFR-01 | Real-time operation | system-wide | TC-PERF-03 | Session performance review |
| NFR-02 | Acceptable FPS | `vision`, `gestures` | TC-PERF-04 | FPS measurement |
| NFR-03 | Low interaction latency | system-wide | TC-PERF-05 | Latency measurement |
| NFR-04 | Mandatory cursor stability | `controls`, `gestures` | TC-UX-01 | Cursor jitter review |
| NFR-05 | Practical recognition quality | `gestures` | TC-GEST-10 | Recognition evaluation |
| NFR-06 | False-positive prevention | `gestures` | TC-GEST-11 | False-positive count |
| NFR-07 | False-negative measurement | `gestures` | TC-GEST-12 | False-negative count |
| NFR-08 | Scale-normalized features | `gestures` | TC-GEST-13 | Normalization review |
| NFR-09 | Moderate lighting robustness | `vision`, `gestures` | TC-ENV-01 | Lighting variation test |
| NFR-10 | Temporary hand disappearance handling | `vision`, `gestures` | TC-ENV-02 | Hand-loss recovery test |
| NFR-11 | Usable orientation range | `gestures` | TC-ENV-03 | Orientation range test |
| NFR-12 | No command bursts after reacquisition | `gestures`, `controls` | TC-SAFE-04 | Reacquisition test |
| NFR-13 | Usability | system-wide | TC-UX-02 | Usability review |
| NFR-14 | Reliability | system-wide | TC-REL-01 | Repeat-run comparison |
| NFR-15 | Maintainability/modularity | system-wide | TC-ARCH-01 | Module boundary review |
| NFR-16 | Adjustable parameters | `gestures`, `utils` | TC-CONF-01 | Parameter update test |
| NFR-17 | Safe termination | `controls`, `utils` | TC-SAFE-05 | Termination test |
| NFR-18 | Desktop compatibility | `controls` | TC-OS-01 | OS command verification |
| NFR-19 | Core stack compatibility | system-wide | TC-ENV-04 | Dependency/runtime check |
| NFR-20 | Robustness validation suite | `experiments` | TC-ENV-05 | Robustness test report |
| NFR-21 | Security-sensitive limitation | docs, `controls` | TC-RISK-01 | Limitation review |
| HW-01 to HW-04 | Hardware assumptions | deployment | TC-HW-01 | Hardware verification checklist |
| SW-01 to SW-04 | Software constraints | system-wide | TC-SW-01 | Stack compliance review |
| ERR-01 to ERR-10 | Failure handling | `vision`, `controls`, `utils` | TC-ERR-01 to TC-ERR-10 | Error scenario logs |
| DD-01 to DD-15 | Frozen design decisions | docs | TC-DESIGN-01 | Design review record |

---

## Document Control Notes

- Requirements marked **Mandatory** define core delivery expectations.
- Requirements marked **Desirable** or **Optional** shall not block initial core implementation.
- Gesture geometric/temporal details are specified in `docs/gesture_specification.md`; numeric thresholds remain experimentally determined.
- This specification is reviewed and finalized at the decision level; numeric thresholds for FPS, latency, accuracy, stability, debounce, hand-loss timing, and gesture geometry shall be added only after experimental evidence is available.
