# Robot Arm Project: Complete Development History

**Repository:** `milliyin/robot`

**History covered:** initial repository commit `1f42602` through `f68ca40`

**Cutoff date:** 15 December 2026

**Purpose:** preserve the technical decisions, calibration values, digital-twin work, taught robot motions, gesture-control integration, machine-learning experiments, Jetson deployment, measured results, and known limitations in one place.

## 1. Project overview

The project developed from a measured six-servo robot arm into a gesture-controlled pick-and-place system. The final architecture at the cutoff commit was:

```text
Camera
  -> MediaPipe hand landmarks
  -> landmark normalization
  -> rule-based, PyTorch, ONNX, or TensorRT classifier
  -> confidence filtering and temporal smoothing
  -> hold and re-arm command gate
  -> Open Palm = pickup / Fist = drop
  -> calibrated robot controller
  -> PyBullet digital twin
  -> Arduino/PCA9685 or direct Jetson/PCA9685 hardware output
```

The implementation was deliberately split into independent layers:

1. **Mechanical model:** measured dimensions and safe joint limits in [`robotic_arm.urdf`](./robotic_arm.urdf).
2. **Servo calibration:** robot-space angles to measured PWM values in [`config/servo_calibration.json`](./config/servo_calibration.json).
3. **Canonical controller:** one robot-space state, fanned out to simulation and hardware by [`robot/controller.py`](./robot/controller.py).
4. **Motion layer:** named poses, smooth interpolation, pickup and drop sequences in [`robot/poses.py`](./robot/poses.py) and [`main.py`](./main.py).
5. **Gesture layer:** camera capture, MediaPipe, classification, smoothing, command gating, and callbacks in [`gesture/`](./gesture/) and [`traning/ml/`](./traning/ml/).
6. **Deployment layer:** PyTorch, ONNX, TensorRT, CSI-camera support, Jetson profiling, and reports under [`traning/`](./traning/).

Gesture recognition is an input method, not a safety system. Joint limits, motion limits, workspace checks, an unloaded arm during testing, and an independent emergency stop remain necessary for physical operation.

---

## 2. Phase 1: measured robot and digital-twin foundation

### 2.1 Initial digital-twin commit

Commit `1f42602` created the initial measured digital-twin project. It introduced the URDF, calibration configuration, PyBullet backend, controller, hardware bridges, firmware, tests, and the first progress/design documents.

The design goal was to keep physical calibration separate from geometric modelling:

- The URDF describes links, axes, limits, fingers, and the tool frame.
- Calibration JSON describes servo references and PWM mappings.
- The controller stores robot-space angles and gripper opening.
- Simulation receives radians and metres.
- Hardware receives safe calibrated PWM values.

This separation prevented servo-specific PWM values from contaminating forward kinematics or simulation geometry.

### 2.2 Measured geometry

The model used these measured dimensions:

| Measurement | Value |
|---|---:|
| Base plate to S1 axis | 0.030 m |
| S1-to-S2 axis gap | 0.000 m |
| S2-to-S3 axis distance | 0.125 m |
| S3-to-S4 axis distance | 0.110 m |
| S4-to-S5 axis gap | 0.000 m |
| S5 axis to gripper/tool tip | 0.117 m |
| Maximum gripper opening | 0.052 m |

The URDF defines five revolute arm joints and two symmetric prismatic gripper fingers. `tool0` is fixed at the centre of the gripper tip. The gripper fingers each travel up to 0.026 m, giving a total maximum opening of 0.052 m.

### 2.3 Joint axes and safe ranges

| Servo | Robot joint | Axis | Safe robot-space range |
|---|---|---|---:|
| S1 | Base rotation | +Z | -130 deg to +95 deg |
| S2 | Shoulder | +Y | -57 deg to +90 deg |
| S3 | Elbow | +Y | 0 deg to +142 deg |
| S4 | Wrist pitch | +Y | -35 deg to +140 deg |
| S5 | Wrist roll | +Z | -52 deg to +160 deg |
| S6 | Gripper | Symmetric opening | 0.000 m to 0.052 m |

S1 hard mechanical contact had been observed near PWM 74 and 555. Those values were not adopted as operating limits; software clamps S1 to PWM 90 through 540.

### 2.4 Servo calibration

The final calibration at the cutoff is stored in [`config/servo_calibration.json`](./config/servo_calibration.json):

| Servo | Zero/reference | Minimum robot angle and PWM | Maximum robot angle and PWM | Safe PWM |
|---|---|---|---|---:|
| S1 | 0 deg = 284 | -130 deg = 540 | +95 deg = 90 | 90..540 |
| S2 | 0 deg = 200 | -57 deg = 75 | +90 deg = 420 | 75..420 |
| S3 | 0 deg = 550 | 0 deg = 550 | +142 deg = 250 | 250..550 |
| S4 | 0 deg = 150 | -35 deg = 75 | +140 deg = 470 | 75..470 |
| S5 | 0 deg = 190 | -52 deg = 75 | +160 deg = 555 | 75..555 |
| S6 | Open = 250 | 0.052 m = 250 | 0.000 m = 400 | 250..400 |

Safe startup PWM values are:

```text
S1=284, S2=200, S3=550, S4=150, S5=190, S6=250
```

[`robot/calibration.py`](./robot/calibration.py) performs piecewise-linear interpolation around each measured zero/reference point. Before conversion, robot-space angles are clamped to their safe limits. PWM is clamped again after interpolation. Gripper opening is similarly clamped to 0 through 0.052 m before conversion to PWM 400 through 250.

### 2.5 URDF and digital twin

[`robotic_arm.urdf`](./robotic_arm.urdf) contains:

- a fixed mobile-base visual body and arm base;
- S1 through S5 revolute joints;
- measured safe angular limits;
- simple visual, collision, inertial, and mass properties;
- two symmetric prismatic gripper fingers; and
- fixed `tool0` at the gripper-centre tip.

[`simulation/pybullet_sim.py`](./simulation/pybullet_sim.py) provides both GUI and headless DIRECT modes. On startup it:

1. connects to PyBullet;
2. enables gravity;
3. loads the URDF with a fixed base;
4. discovers joints and links by name;
5. rejects models missing required arm/finger joints or `tool0`;
6. accepts S1-S5 positions in radians;
7. opens or closes the two fingers symmetrically; and
8. returns the current `tool0` position and orientation.

The original smoke test produced the zero-pose tool position:

```text
tool0 = (0.0, 0.0, 0.3820) m
```

### 2.6 Forward kinematics

[`robot/kinematics.py`](./robot/kinematics.py) implements raw URDF/base-frame forward kinematics for S1-S5. The transform chain is:

```text
Tz(0.030)
Rz(S1)
Ry(S2)
Tz(0.125)
Ry(S3)
Tz(0.110)
Ry(S4)
Rz(S5)
Tz(0.117)
```

Two public interfaces are available:

```python
forward_kinematics_rad({"s1": ..., "s2": ..., "s3": ..., "s4": ..., "s5": ...})
forward_kinematics_deg({"s1": ..., "s2": ..., "s3": ..., "s4": ..., "s5": ...})
```

The implementation requires exactly S1-S5, rejects unknown or missing names, and rejects angles outside the URDF safe ranges.

The historical comparison with PyBullet was:

| Pose | FK XYZ (m) | PyBullet XYZ (m) | Maximum absolute difference |
|---|---|---|---:|
| Home | (0.000000, 0.000000, 0.382000) | (0.000000, 0.000000, 0.382000) | 0.000000 m |
| Pose A | (0.203579, 0.074097, 0.293374) | (0.203605, 0.074106, 0.293341) | 0.000034 m |
| Pose B | (0.264137, -0.096138, 0.196192) | (0.264143, -0.096140, 0.196164) | 0.000029 m |

S5 rotates around the same axis as the final tool offset, so wrist roll changes orientation but does not materially change `tool0` XYZ. Gripper opening also does not change `tool0` XYZ.

### 2.7 Controller and hardware fan-out

[`robot/controller.py`](./robot/controller.py) owns the canonical state:

- S1-S5 joint angles in degrees; and
- gripper opening in metres.

Every state update is emitted to attached backends:

```text
Robot-space degrees
  -> radians for PyBullet
  -> calibrated PWM for hardware
```

The controller does not read calibration truth from simulation or hardware. This one-way fan-out ensures that the same intended state drives both the digital twin and physical output.

Two hardware paths were implemented:

1. **Arduino serial:** [`hardware/arduino_serial.py`](./hardware/arduino_serial.py) sends six comma-separated integer PWM values at up to 30 Hz and terminates each packet with a newline.
2. **Direct Jetson I2C:** [`hardware/jetson_pca9685.py`](./hardware/jetson_pca9685.py) writes the same six safe PWM values directly to PCA9685 channels 0-5. The PCA9685 carrier frequency is 50 Hz, while software command updates are rate-limited to at most 30 Hz by default.

Example serial packet:

```text
284,200,550,150,190,250\n
```

Both paths independently clamp every channel. A missing serial port or unavailable Jetson I2C library disables hardware without making the simulation unusable.

### 2.8 Firmware hardening

The Arduino firmware in [`firmware/robot_arm.ino`](./firmware/robot_arm.ino) and its sketch-folder copy:

- initializes the PCA9685;
- applies safe startup PWM values;
- accepts exactly six comma-separated integer PWM fields;
- rejects malformed packets;
- clamps each channel independently; and
- writes channels 0-5 through the Adafruit PWM Servo Driver library.

This replaced the older protocol where Python transmitted nominal 0-180 servo angles and firmware performed a generic angle-to-PWM map. The revised protocol transmits already calibrated PWM values and still clamps them on-device as a second boundary.

### 2.9 Initial verification

The foundation phase recorded:

- 31 Python tests passing;
- successful independent URDF parsing;
- successful PyBullet DIRECT loading;
- finite `tool0` coordinates;
- calibration endpoint checks;
- serial formatting, rate limiting, and clamping checks;
- controller fan-out checks; and
- firmware parsing/safety checks.

Later commits expanded the test suite with Jetson PCA9685, taught-point, named-pose, gesture, and ML tests.

---

## 3. Phase 2: early repository iteration and camera diagnostics

Commits from 7-14 October 2026 included several short, non-descriptive messages such as `copypastr`, `chacha`, `anotherone`, `gg`, and `copyy`. Their precise intent is not recoverable from the commit subjects alone, so this history does not assign unsupported meanings to them.

The visible direction of that period was:

- copying and refining the robot project across environments;
- revising the URDF;
- adding camera checks and preview utilities;
- developing copy/paste setup helpers; and
- improving camera diagnostics and Jetson notes (`8b95421`).

These commits prepared the repository for running the existing robot stack and camera code on the Jetson platform.

---

## 4. Phase 3: teaching poses and constructing pick-and-place motion

### 4.1 Fixed-point teaching mode

Commit `bed1faf` added teaching mode. The user can run:

```bash
python main.py --teach-points
```

The arm is moved with the normal manual keys, and A, B, or C saves a taught point. [`robot/taught_points.py`](./robot/taught_points.py) stores:

- all current joint angles in degrees; and
- current `tool0` XYZ in metres.

Writes use a temporary file followed by replacement so a partial JSON write is less likely. Re-saving a point replaces only that named entry.

### 4.2 Manual controls

[`main.py`](./main.py) supports:

| Keys | Action |
|---|---|
| `1` / `q` | Increase/decrease S1 by 2 deg |
| `2` / `w` | Increase/decrease S2 by 2 deg |
| `3` / `e` | Increase/decrease S3 by 2 deg |
| `4` / `r` | Increase/decrease S4 by 2 deg |
| `5` / `t` | Increase/decrease S5 by 2 deg |
| `o` / `p` | Open/close gripper by 0.004 m |
| `h` | Home pose and fully open gripper |
| `x` | Print joint angles, `tool0` XYZ, gripper opening, closure percentage, and PWM |
| `Esc` | Exit |

### 4.3 Named joint poses

The current values in [`robot/poses.py`](./robot/poses.py) are:

| Pose | S1 | S2 | S3 | S4 | S5 | Intended role |
|---|---:|---:|---:|---:|---:|---|
| Home | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | Neutral zero pose |
| Pose A | 20.000 | 20.000 | 30.000 | 0.000 | 0.000 | General validation pose |
| Pose B | -20.000 | 30.000 | 40.000 | 10.000 | 20.000 | General validation pose |
| Pose C | 95.000 | -53.713 | 70.207 | 86.573 | 0.000 | General validation pose |
| T0 | 1.941 | -57.000 | 132.726 | 7.995 | 0.000 | Open/home-side pickup start |
| T1 | -34.066 | 38.234 | 90.873 | 0.000 | 90.000 | Approach transition |
| T2 | -36.066 | 44.234 | 76.873 | -35.000 | 96.000 | Open gripper at pickup pose |
| T3 | -36.066 | 44.234 | 76.873 | -35.000 | 96.000 | Same arm pose, gripper closes |
| T4 | 1.941 | -57.000 | 132.726 | 7.995 | 100.000 | Return/lift-side transition |
| T5 | 31.941 | -35.000 | 132.726 | -35.000 | 100.000 | Begin drop transfer, fully closed |
| T6 | 41.941 | -1.000 | 126.726 | -28.000 | 104.000 | Drop location, fully closed |
| T7 | 41.941 | -1.000 | 126.726 | -28.000 | 104.000 | Same pose, gripper opens |

T2 and T3 intentionally use the same S1-S5 geometry; the distinction is gripper state. T6 and T7 follow the same pattern at the drop position.

The pose history was iterative. T1 wrist pitch and wrist roll were revised, T2/T3 were repeatedly adjusted, T4 added wrist-roll orientation, T5-T7 were developed for the drop side, temporary T5.5/T5.4 intermediate transitions were explored, and the final sequence was simplified before `f7d3f35` established the pickup/drop sequences.

### 4.4 Gripper states

The final relevant gripper settings are:

| Transition | Closed fraction | Opening | Approximate PWM |
|---|---:|---:|---:|
| T0 | 0% | 0.0520 m | 250 |
| T2 | 0% | 0.0520 m | 250 |
| T3 | 84.6% | 0.0080 m | 377 |
| T4 | Unchanged | Retains T3 state | Retains previous value |
| T5 | 100% | 0.0000 m | 400 |
| T6 | 100% | 0.0000 m | 400 |
| T7 | 0% | 0.0520 m | 250 |

T0 always forces the gripper fully open. This also ensures the drop sequence ends in a known open state.

### 4.5 Smooth pose movement

Commit `1ddf0ff` added adjustable smooth movement. Named poses do not jump directly to the target. Instead, [`move_to_named_pose()`](./main.py) interpolates each joint with smoothstep easing:

```text
ratio = p^2 * (3 - 2p)
```

The default duration is 3 seconds. Updates occur every 0.04 seconds, giving 75 interpolation steps by default. Duration can be changed with:

```bash
python main.py --pose-duration 5
```

The controller clamps every intermediate state before it reaches simulation or hardware.

### 4.6 Pickup and drop sequences

Commit `f7d3f35` established the two final high-level sequences:

```text
Pickup: T0 -> T1 -> T2 -> T3 -> T4
Drop:   T5 -> T6 -> T7 -> T0
```

Pickup operation:

1. T0 opens the gripper and moves to the start position.
2. T1 approaches the pickup region.
3. T2 reaches the pickup pose with the gripper open.
4. T3 keeps the arm at the same pose and closes the gripper to 84.6%.
5. T4 moves the grasped object away from the pickup pose.

Drop operation:

1. T5 begins the transfer with the gripper fully closed.
2. T6 reaches the drop position while retaining the object.
3. T7 opens the gripper at the same arm pose.
4. T0 returns to the open starting pose.

Keyboard shortcuts are `Y` for pickup and `U` for drop.

---

## 5. Phase 4: rule-based camera gesture control

### 5.1 Initial detector

Commit `2c2b1a5` added the first camera gesture detector. It used MediaPipe Hands, OpenCV display, a rule-based classifier, and tests for Open Palm and Fist geometry.

Subsequent work added:

- a timed detection cycle (`181fff0`);
- a copied/integrated detector on the main branch (`9179464`);
- landmark validation (`69171ca`); and
- a centre-region restriction (`1614ab3`) during the early rule-based phase.

### 5.2 Integration with robot sequences

Commit `6eec12e` connected recognized gestures to motion:

```text
Open Palm -> pickup sequence
Fist      -> drop sequence
Unknown   -> no action
```

[`traning/ml/gesture_callback.py`](./traning/ml/gesture_callback.py) now provides the shared mapping. [`main.py`](./main.py) passes a callback to the detector; when a command gesture is emitted, the matching robot sequence runs through the same calibrated controller used by manual input.

Gesture control requires the direct Jetson PCA9685 backend to be connected. Detection pauses while a robot sequence executes. A cooldown, default 10 seconds, begins after the sequence finishes before camera detection becomes ready again.

Example command:

```bash
python3 main.py --gesture-control --gesture-camera csi
```

---

## 6. Phase 5: machine-learning gesture pipeline

### 6.1 ML pipeline commit

Commit `330d0d7` added the main ML gesture pipeline and Jetson handoff under the deliberately named [`traning/`](./traning/) directory.

The pipeline became:

```text
camera
  -> MediaPipe
  -> 21 x 3 raw landmarks
  -> normalize to 63 values
  -> classifier
  -> confidence rejection
  -> temporal majority smoothing
  -> hold/re-arm gate
  -> callback
  -> calibrated robot controller
```

Four runtime classifier backends are selectable:

- `rule_based` (the preserved default);
- `pytorch`;
- `onnx`; and
- `tensorrt`.

Smoothing is opt-in rather than silently changing the original runtime behaviour.

### 6.2 Dataset collection

[`traning/ml/collect_dataset.py`](./traning/ml/collect_dataset.py) records append-only CSV rows containing:

```text
session_id, label, handedness, timestamp,
x0, y0, z0, ... , x20, y20, z20
```

Collection controls are:

| Key | Action |
|---|---|
| `1` | Open Palm label |
| `2` | Fist label |
| `3` | none label |
| `Space` | Toggle recording |
| `N` | Start a new session |
| `Q` / `Esc` | Stop |

The collector later gained CSI support (`7a1407f`) through the same native GStreamer camera path used on the Nano.

### 6.3 Preprocessing

[`traning/ml/preprocessing.py`](./traning/ml/preprocessing.py) creates a consistent 63-value feature vector:

1. validate a `(21, 3)` finite landmark array;
2. subtract landmark 0 (wrist) from every point;
3. calculate scale from wrist to landmark 9;
4. reject zero scale;
5. divide all centred points by the scale;
6. negate centred X values for a left hand; and
7. flatten to 63 `float32` values.

This removes translation and scale variation and maps left and right hands into a common orientation.

### 6.4 Session split and augmentation

The accepted final training setup used:

- training sessions 1, 2, 6, and 7;
- 5,465 learning samples;
- test sessions 3 and 4;
- 1,921 test samples;
- session-based separation rather than random neighbouring-frame splitting; and
- seed 42.

This is approximately a 74% learning / 26% test split. It was not forced to 80/20 because complete recording sessions were kept intact to reduce frame leakage.

Augmentation applied:

- in-plane rotation up to +/-15 degrees;
- coordinate scaling from 0.9 to 1.1; and
- Gaussian jitter with standard deviation 0.01.

On the available complete held-out validation fold, augmentation improved accuracy from 88.02% to 89.30% and macro F1 from 0.886 to 0.896. Validation selected 22 epochs.

### 6.5 Accepted model

The accepted classifier in [`traning/ml/model.py`](./traning/ml/model.py) is:

```text
63 inputs
  -> Linear(63, 128)
  -> ReLU
  -> Dropout(0.2)
  -> Linear(128, 64)
  -> ReLU
  -> Dropout(0.2)
  -> Linear(64, 3)
```

It has 16,643 trainable parameters and outputs Open Palm, Fist, or none.

Training used:

- Adam optimizer;
- learning rate 0.001;
- batch size 64;
- 22 epochs;
- inverse-frequency class weights;
- weighted cross-entropy loss; and
- deterministic seed 42.

The accepted artifacts are:

- [`traning/models/gesture_classifier.pth`](./traning/models/gesture_classifier.pth);
- [`traning/models/gesture_classifier.onnx`](./traning/models/gesture_classifier.onnx);
- [`traning/models/gesture_classifier_fp32.engine`](./traning/models/gesture_classifier_fp32.engine); and
- [`traning/models/gesture_classifier_fp16.engine`](./traning/models/gesture_classifier_fp16.engine).

### 6.6 Accepted classification results

On the 1,921-sample human-labelled test set:

| Method | Accuracy | Macro F1 |
|---|---:|---:|
| Rule-based baseline | 67.05% | 0.623 |
| Accepted learned model | **93.55%** | **0.935** |

The improvement was 26.50 percentage points in accuracy.

Accepted-model confusion matrix:

| True / predicted | Open Palm | Fist | none |
|---|---:|---:|---:|
| Open Palm | 612 | 1 | 15 |
| Fist | 2 | 626 | 19 |
| none | 41 | 46 | 559 |

Rule-based confusion matrix:

| True / predicted | Open Palm | Fist | none |
|---|---:|---:|---:|
| Open Palm | 597 | 4 | 27 |
| Fist | 10 | 567 | 70 |
| none | 437 | 85 | 124 |

The learned model's largest remaining weakness was rejecting ambiguous `none` poses. The rule baseline was much weaker on this class because its Unknown output only meant that fixed Open Palm/Fist rules were not satisfied; it did not learn a true `none` class.

### 6.7 Confidence, smoothing, hold, and re-arm

[`traning/ml/smoothing.py`](./traning/ml/smoothing.py) implements:

- confidence rejection;
- majority voting over a fixed window; and
- hand-loss handling.

The recommended settings were selected using validation data:

| Setting | Value |
|---|---:|
| Confidence threshold | 0.80 |
| Majority window | 7 frames |
| Low-latency alternative | 5 frames |
| Consecutive missing frames before clearing | 3 |
| Minimum stable hold | 300 ms |
| Re-arm absence time | 1,000 ms |

[`traning/ml/command_gate.py`](./traning/ml/command_gate.py) emits a stable gesture once per explicit re-arm cycle. It does not re-arm on a short `Unknown` classification gap. The hand/invalid state must remain absent long enough to satisfy the re-arm timer.

Several commits hardened this behaviour:

- `dfe3bc6`: respected the hand-loss timeout before re-arming;
- `8c54966`: limited commands to one instance of each gesture per hand-presence cycle; and
- `cf3f854`: added re-arm debounce after hand loss.

The classified-Unknown re-arm fix reduced a held session-1 replay from 10 emitted commands to 3. These replay counts were examples over limited real segments, not robust field rates.

---

## 7. Phase 6: Jetson Nano and TensorRT deployment

### 7.1 Device environment

Measured Nano environment:

| Component | Measured value |
|---|---|
| Device | Original Jetson Nano 4 GB |
| L4T | 32.7.6 |
| Ubuntu | 18.04.6 LTS |
| Python | 3.6.9 |
| CUDA | 10.2.300 |
| TensorRT | 8.2.1.8 |
| PyTorch | 1.6.0 |
| Camera | Pi Camera v2 / IMX219 |
| MediaPipe | Community build; no `__version__` attribute |

Compatibility work removed unnecessary `psutil` and scikit-learn requirements from device evaluation, supported old PyTorch loading behaviour, and tolerated unversioned MediaPipe packages.

### 7.2 Native CSI capture

Commit `a31bc6b` replaced unreliable OpenCV GStreamer capture on the Nano with a native `gi.repository.Gst` appsink pipeline. The camera path uses `nvarguscamerasrc`, converts NVMM/NV12 through `nvvidconv`, and supplies BGR frames to Python.

Measured CSI MediaPipe smoke-test result:

- 842 frames;
- 346 hand-detected frames;
- 28.372 ms mean MediaPipe latency;
- 27.730 ms median latency; and
- 27.873 FPS.

### 7.3 Nano validation data

The human-labelled Nano validation set contained 1,581 landmark samples:

| Class | Samples |
|---|---:|
| Open Palm | 533 |
| Fist | 505 |
| none | 543 |

Accepted PyTorch model results:

- accuracy: 81.28%;
- macro F1: 0.803; and
- none recall: 55.43%.

Confusion matrix:

| True / predicted | Open Palm | Fist | none |
|---|---:|---:|---:|
| Open Palm | 513 | 11 | 9 |
| Fist | 7 | 471 | 27 |
| none | 132 | 110 | 301 |

The lower Nano result indicated deployment-domain shift caused by camera conditions, framing, and a different MediaPipe build. It was not hidden or replaced by an expected value.

### 7.4 ONNX and TensorRT

The PyTorch model was exported to ONNX IR 7 / opset 13. ONNX argmax parity with PyTorch was 100% on the checked real samples.

FP32 and FP16 TensorRT engines were built on the Nano. TensorRT 8.2 uses binding indices and `execute_v2`. Because PyCUDA was unavailable, commit `9ffd459` added a CUDA Runtime fallback through `libcudart.so` and `ctypes`.

Both engines matched the accepted PyTorch prediction on every saved Nano sample:

| Engine | Matching predictions | Agreement |
|---|---:|---:|
| TensorRT FP32 | 1,581 / 1,581 | 100% |
| TensorRT FP16 | 1,581 / 1,581 | 100% |

This is prediction agreement, not classification accuracy. It means conversion did not change the final class selected by PyTorch.

Raw `trtexec` measurements were:

| Engine | Host mean | GPU mean |
|---|---:|---:|
| FP32 | 0.332 ms | 0.242 ms |
| FP16 | 0.310 ms | 0.225 ms |

### 7.5 Fair end-to-end comparison

The final fair comparison used the same 600-frame, 320x240 recorded video:

| Backend | FPS | End-to-end latency | Classifier latency | Process RSS |
|---|---:|---:|---:|---:|
| Rules | **34.06** | **29.06 ms** | **0.050 ms** | **190.4 MB** |
| TensorRT FP32 | 33.18 | 29.88 ms | 0.812 ms | 1,147.2 MB |
| TensorRT FP16 | 32.60 | 30.43 ms | 0.908 ms | 1,148.6 MB |
| PyTorch | 29.16 | 33.93 ms | 4.665 ms | 1,972.8 MB |

Although FP16 was marginally faster in raw engine timing, FP32 was slightly faster in the measured complete Python pipeline. FP32 was therefore selected as the preferred deployed engine.

The main performance conclusion was that MediaPipe dominated end-to-end time. The learned TensorRT classifier greatly increased accuracy over rules while reducing throughput by only 0.88 FPS and adding only 0.82 ms to the measured full pipeline.

---

## 8. Phase 7: error analysis and rejected experiments

The project preserved negative results instead of replacing the accepted model whenever a new experiment looked promising on a partial metric.

### 8.1 Nano none-class analysis

The Nano matrix showed 242 of 543 true-none frames classified as Open Palm or Fist. A threshold sweep from 0.50 to 0.95 raised none recall to 70.17% at 0.95 but reduced gesture recall to 87.48%.

Inspection of the 40 highest-confidence false-none frames found:

- all were predicted Open Palm above 99.94% confidence;
- 36 of 40 passed all five extension checks; and
- nearest training neighbours were usually Open Palm.

This exposed a label-convention problem: a relaxed open hand and an intentional Open Palm can have identical static geometry. Landmark geometry cannot infer human intent when the pose is the same.

### 8.2 HaGRID hard-negative experiment

Commit `cef34d5` evaluated public HaGRID samples as additional `none` examples. The experiment selected classes such as one, two-up, peace, three, four, OK, like, call, and no-gesture, then extracted 2,063 usable MediaPipe landmark samples.

Result:

- test accuracy fell from 93.55% to 92.61%; and
- Nano raw none recall fell from 55.43% to 54.70%.

The candidate was rejected and stored separately under [`traning/models/hagrid/`](./traning/models/hagrid/) and [`traning/results/hagrid/`](./traning/results/hagrid/).

### 8.3 Fully extended-hand convention experiment

Commit `2fe3dee` tested a narrow copied-label convention in which a `none` row passing all five extension checks became Open Palm.

On the copied Nano labels, 123 rows changed and accepted-model none recall increased. However, that result used a changed definition of ground truth and was not directly comparable with the original human-intent labels. The separately retrained candidate did not provide a valid replacement for the accepted model.

### 8.4 Provisional rule labeler and retraining

Commits `1697208`, `7c5bf3e`, and `51a18d8` added, evaluated, and documented a rule-derived label experiment.

The provisional labeler used four non-thumb extension ratios:

- closed below 1.4;
- extended above 1.6; and
- borderline between 1.4 and 1.6, causing discard.

On Nano validation data it produced:

- Open Palm: 621;
- Fist: 603;
- none: 210; and
- discard: 147 (9.30%).

The rule-labelled training copy retained 4,998 rows after excluding 467 discards. Leave-one-session-out results appeared high, but sessions 2 and 6 had only 9 and 1 `none` validation samples, making accuracy misleading.

On untouched human-labelled Nano data:

| Model | Accuracy | Macro F1 | none recall |
|---|---:|---:|---:|
| Accepted model | **81.28%** | **0.803** | **55.43%** |
| Rule-derived candidate | 71.03% | 0.677 | 30.76% |

None-to-gesture error worsened from 44.57% to 69.24%. The candidate was rejected. This became evidence that deterministic geometry labels cannot replace human intent labels.

### 8.5 Final model decision

The accepted original model remained deployed because it had:

- the strongest valid 93.55% test accuracy;
- macro F1 of 0.935;
- the strongest valid human-labelled Nano result among directly comparable candidates;
- 100% TensorRT agreement on 1,581 Nano samples; and
- real-time FP32 TensorRT performance.

Rejected candidates remain isolated under their own model/result directories and must not overwrite the accepted artifacts.

---

## 9. Reporting and reproducibility

The ML effort generated:

- data collectors and summaries;
- training and cross-validation outputs;
- confusion matrices;
- calibration and precision-recall plots;
- smoothing sweeps;
- command timelines;
- laptop and Nano benchmark tables;
- TensorRT build/parity results;
- a full LaTeX FYP report; and
- a concise training/deployment report.

Commit `f68ca40`, the cutoff for this history, added the standalone concise report and reproducible source:

- [`traning/report/Concise_Training_Deployment_Report_Final.pdf`](./traning/report/Concise_Training_Deployment_Report_Final.pdf);
- [`traning/report/latex/concise_report.tex`](./traning/report/latex/concise_report.tex);
- [`traning/report/latex/make_concise_assets.py`](./traning/report/latex/make_concise_assets.py); and
- [`traning/report/latex/build_concise_report.ps1`](./traning/report/latex/build_concise_report.ps1).

The accepted model and original data were protected with recorded SHA-256 hashes in [`JETSON_HANDOFF.md`](./JETSON_HANDOFF.md). Experimental data and candidates were created as copies rather than destructive replacements.

---

## 10. Important commit timeline

The table below highlights technically meaningful milestones. Short early commit names with unclear intent are retained in Git but are not assigned invented descriptions here.

| Commit | Date | Milestone |
|---|---|---|
| `1f42602` | 2026-10-02 | Initial measured digital twin, calibration, simulation, controller, firmware, and tests |
| `620e01c` | 2026-10-07 | URDF update |
| `8b95421` | 2026-10-14 | Camera diagnostics and Jetson notes improved |
| `bed1faf` | 2026-12-04 | Fixed-point teaching mode |
| `62ddc88` | 2026-12-04 | T0 pose and binding |
| `dff46f3` | 2026-12-04 | T1 pose and binding |
| `2c2b1a5` | 2026-12-04 | Camera gesture detection |
| `2bd7925` | 2026-12-04 | T2/T3 gripper poses |
| `181fff0` | 2026-12-04 | Timed gesture-detection cycle |
| `4a6464c` | 2026-12-07 | T4 wrist-roll pose |
| `7679dbc` | 2026-12-07 | T5 transition |
| `fd0d44c` | 2026-12-07 | T6/T7 gripper transitions |
| `1ddf0ff` | 2026-12-11 | Adjustable smooth pose movement |
| `f7d3f35` | 2026-12-11 | Final pickup and drop sequences |
| `6eec12e` | 2026-12-11 | Gesture-controlled robot sequences integrated |
| `69171ca` | 2026-12-11 | Landmark validation before classification |
| `1614ab3` | 2026-12-11 | Centre-region restriction for early detector |
| `330d0d7` | 2026-12-13 | ML gesture pipeline and Jetson handoff |
| `a31bc6b` | 2026-12-15 | Native GStreamer CSI capture |
| `7a1407f` | 2026-12-15 | CSI source in dataset collector |
| `eaaf747` | 2026-12-15 | Jetson model evaluation support |
| `dfe3bc6` | 2026-12-15 | Hand-loss timeout before re-arm |
| `8c54966` | 2026-12-15 | Command limiting per hand-presence cycle |
| `9ffd459` | 2026-12-15 | TensorRT runtime without PyCUDA |
| `77df12d` | 2026-12-15 | TensorRT deployment benchmarks |
| `cf3f854` | 2026-12-15 | Command re-arm debounce |
| `d37b220` | 2026-12-15 | Nano validation and TensorRT results |
| `6f34418` | 2026-12-15 | Optimized MediaPipe pipeline profiling |
| `a96f49e` | 2026-12-15 | Isolated Jetson pipeline profiling |
| `8ae4637` | 2026-12-15 | Fair same-video backend profiling |
| `3299b7a` | 2026-12-15 | Nano confusion matrices |
| `c956b3c` | 2026-12-15 | Nano none-class error analysis |
| `cef34d5` | 2026-12-15 | Rejected HaGRID hard-negative experiment |
| `2fe3dee` | 2026-12-15 | Extended-open-hand relabel experiment |
| `1697208` | 2026-12-15 | Provisional landmark rule labeler |
| `7c5bf3e` | 2026-12-15 | Rule-labelled candidate evaluation |
| `51a18d8` | 2026-12-15 | Rejected rule-label experiment documented |
| `f68ca40` | 2026-12-15 | Concise training and deployment report |

---

## 11. Current operation at the cutoff

### Simulation only

```bash
python main.py
```

### Headless simulation

```bash
python main.py --no-gui
```

### Simulation plus Arduino serial hardware

```bash
python main.py --hardware --port COM6
```

### Simulation plus direct Jetson PCA9685

```bash
python3 main.py --jetson-pca9685
```

### Integrated gesture control

```bash
python3 main.py \
  --gesture-control \
  --gesture-camera csi \
  --gesture-backend tensorrt \
  --gesture-smoothing \
  --gesture-confidence 0.80 \
  --gesture-window 7 \
  --gesture-hand-lost 3 \
  --gesture-min-hold-ms 300 \
  --gesture-rearm-ms 1000
```

At runtime:

1. PyBullet always receives the robot state.
2. Gesture control requires a connected direct Jetson PCA9685 backend.
3. The camera feeds MediaPipe landmarks.
4. The selected classifier predicts a label and confidence.
5. Optional smoothing filters low-confidence and unstable labels.
6. The gate requires a stable hold and prevents repeats.
7. Open Palm runs pickup; Fist runs drop; Unknown does nothing.
8. Camera detection pauses during movement and resumes after cooldown.

---

## 12. Known limitations and unfinished work

At commit `f68ca40`, the major known limitations were:

1. **Fresh independent final evaluation was not run.** The protected fresh-test workflow must only run after explicit authorization.
2. **Gesture intent remains ambiguous from static landmarks.** A relaxed open hand can be geometrically indistinguishable from an intentional command.
3. **Nano `none` recall remained 55.43%.** Temporal gating reduces command risk but does not eliminate classifier ambiguity.
4. **MediaPipe remained the main latency bottleneck.** TensorRT significantly reduced classifier cost but could not remove landmark-extraction cost.
5. **Real-world coordinate-frame mapping remained separate from raw URDF FK.** Simulated and measured real XYZ values showed a frame mismatch that should not be hidden inside the FK equations.
6. **No general inverse-kinematics planner was implemented.** The working manipulation sequence used tested named joint poses.
7. **No general collision-aware trajectory planner was implemented.** Smooth interpolation reduced abrupt movement but did not provide obstacle avoidance.
8. **Gesture control is not a safety system.** Physical limits, workspace clearance, emergency stopping, and supervised commissioning remain required.
9. **Dataset diversity metadata was incomplete.** Subject, background, hand, and lighting counts were not fully encoded.
10. **Offline landmark CSVs omit no-hand frames.** They cannot fully reproduce live hand-loss and re-arm timing.

---

## 13. Source map

| Area | Primary files |
|---|---|
| Geometry and limits | [`robotic_arm.urdf`](./robotic_arm.urdf) |
| Servo calibration | [`config/servo_calibration.json`](./config/servo_calibration.json), [`robot/calibration.py`](./robot/calibration.py) |
| Digital twin | [`simulation/pybullet_sim.py`](./simulation/pybullet_sim.py) |
| Forward kinematics | [`robot/kinematics.py`](./robot/kinematics.py) |
| Controller | [`robot/controller.py`](./robot/controller.py) |
| Named poses | [`robot/poses.py`](./robot/poses.py) |
| Taught points | [`robot/taught_points.py`](./robot/taught_points.py) |
| Arduino communication | [`hardware/arduino_serial.py`](./hardware/arduino_serial.py) |
| Direct Jetson PCA9685 | [`hardware/jetson_pca9685.py`](./hardware/jetson_pca9685.py) |
| Arduino firmware | [`firmware/robot_arm.ino`](./firmware/robot_arm.ino) |
| Main manual/gesture runner | [`main.py`](./main.py) |
| Rule-based gesture code | [`gesture/`](./gesture/) |
| Dataset and preprocessing | [`traning/ml/collect_dataset.py`](./traning/ml/collect_dataset.py), [`traning/ml/preprocessing.py`](./traning/ml/preprocessing.py) |
| Model and training | [`traning/ml/model.py`](./traning/ml/model.py), [`traning/ml/train_classifier.py`](./traning/ml/train_classifier.py) |
| Runtime smoothing and commands | [`traning/ml/smoothing.py`](./traning/ml/smoothing.py), [`traning/ml/command_gate.py`](./traning/ml/command_gate.py), [`traning/ml/gesture_callback.py`](./traning/ml/gesture_callback.py) |
| ONNX/TensorRT | [`traning/ml/export_onnx.py`](./traning/ml/export_onnx.py), [`traning/ml/tensorrt_classifier.py`](./traning/ml/tensorrt_classifier.py) |
| Accepted metrics | [`traning/results/metrics.json`](./traning/results/metrics.json) |
| Nano results | [`traning/results/jetson/`](./traning/results/jetson/) |
| Full report | [`traning/report/FYP_Report.pdf`](./traning/report/FYP_Report.pdf) |
| Concise report | [`traning/report/Concise_Training_Deployment_Report_Final.pdf`](./traning/report/Concise_Training_Deployment_Report_Final.pdf) |
| Historical progress | [`progress.md`](./progress.md) |
| Jetson operational handoff | [`JETSON_HANDOFF.md`](./JETSON_HANDOFF.md) |

---

## 14. Final state summary

By commit `f68ca40`, the repository contained a measured and calibrated robot-arm digital twin, safe PWM conversion, dual hardware paths, forward kinematics, manual and taught poses, smooth pickup/drop sequences, camera gesture control, a trained three-class landmark MLP, ONNX and TensorRT deployment, Nano CSI support, temporal command protection, extensive benchmarking/error analysis, preserved negative experiments, and reproducible technical reports.

The selected final combination was:

```text
Pi Camera / video
  -> MediaPipe
  -> normalized 63-value landmarks
  -> accepted MLP
  -> TensorRT FP32
  -> threshold 0.80
  -> 7-frame majority smoothing
  -> 300 ms hold
  -> 1,000 ms absence re-arm
  -> Open Palm pickup / Fist drop
  -> smooth named-pose sequence
  -> calibrated PCA9685 commands
  -> synchronized PyBullet digital twin
```

This system provided a large measured accuracy improvement over fixed gesture rules while preserving real-time operation on the Jetson Nano.
