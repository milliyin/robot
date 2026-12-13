# Jetson Nano Session Handoff

## 1. PURPOSE AND CURRENT STATE

This project controls a robotic arm from hand gestures through `camera -> MediaPipe -> normalize -> classifier -> smoothing -> hold gate -> callback -> controller`. The laptop-side ML pipeline, PyTorch/ONNX backends, smoothing, mock-controller checks, repeated laptop benchmarks, TensorRT preparation, report-data package, and compiled LaTeX report are complete under [`traning/ml/`](traning/ml/), [`traning/results/`](traning/results/), and [`traning/report/FYP_Report.pdf`](traning/report/FYP_Report.pdf). Pending work is on-device Jetson validation, one-time fresh independent evaluation, and updating the final report with measured Jetson/fresh-test results. The accepted model is [`traning/models/gesture_classifier.pth`](traning/models/gesture_classifier.pth) and [`traning/models/gesture_classifier.onnx`](traning/models/gesture_classifier.onnx); the ONNX graph is IR 7/opset 13 (`traning/models/gesture_classifier.onnx`, checked by `ml.export_onnx`). On viewed sessions 3+4 it achieved 93.55% accuracy, macro F1 0.935, and confusion matrix `[[612,1,15],[2,626,19],[41,46,559]]` from [`traning/results/metrics.json`](traning/results/metrics.json). The audited-relabel candidate was **REJECTED**: it achieved 67.41% accuracy and 0.639 macro F1, and lives only in [`traning/models/audited/`](traning/models/audited/) and [`traning/results/audited/`](traning/results/audited/); never deploy or overwrite the accepted model with it. The compiled report exists, but its Jetson and fresh-test sections remain pending in [`traning/report/latex/`](traning/report/latex/).

## 2. HARD RULES FOR THE NEXT AGENT

1. Never read, create, or overwrite `traning/data/fresh_test_session.csv` unless the user says exactly **"run final eval"**. Final evaluation runs once with `--final-eval`; before implementing/running it, add a persistent completion marker. Refuse a second run unless `--force` is supplied **and** the user explicitly approves it.
2. Never tune thresholds, temporal window `N`, hold time, command threshold, or any other setting using sessions 3 and 4 (viewed test data) or the fresh session.
3. Never modify [`gesture/gesture_classifier.py`](gesture/gesture_classifier.py), [`robot/controller.py`](robot/controller.py), the original datasets, or accepted model files. Any experiment must use a copy or a new directory.
4. Frozen original hashes (SHA-256):
   - `traning/data/gesture_dataset.csv`: `56f7dbe71d8103903f702ab80269f104f51c69b58e70068554c595bf4cc00e36`
   - `traning/data/test_session.csv`: `7848bc3e0fd1898c3796a13e17add99eed0595c005e8399467b2b700920eb16b`
   - `traning/models/gesture_classifier.pth`: `12e1a27da984aa5ebdcf401f9f580cdf0ca7824fb87ae2f682e63aa0d3b5257f`
   - `traning/models/gesture_classifier.onnx`: `572fb624dec5d49dde28c2618f17d0fa6983c1f87fb9dbe29c0400c8d480466c`
5. Never mix laptop and Jetson measurements. Every result row must have a `device` column set to `laptop` or `jetson`.
6. Never move the physical arm without the user's explicit go-ahead, configured speed/range limits, confirmed emergency stop, unloaded arm, and clear workspace.
7. Do not install large system packages, change power settings, flash/upgrade JetPack, run `apt upgrade`, or run `pip install --upgrade` against system packages without asking first.
8. Do not claim a result that was not measured on the device. Report negative results unchanged.
9. Gesture control is **not a safety system**.
10. The current worktree already contains accepted prior modifications (`main.py`, `gesture/gesture_detector.py`, and untracked `traning/`). Do not revert them merely to make `git status` clean; isolate and report new Jetson changes.

## 3. FROZEN RUNTIME SETTINGS

- Default backend: `rule_based` in [`main.py`](main.py) and [`gesture/gesture_detector.py`](gesture/gesture_detector.py).
- Smoothing: off by default (`--gesture-smoothing` / `--smooth` are opt-in) in [`main.py`](main.py) and [`gesture/gesture_detector.py`](gesture/gesture_detector.py).
- Recommended display confidence threshold: `0.80`; temporal window `N=7`; low-latency alternative `N=5`; hand-lost count `M=3`; hold `300 ms`, from [`traning/results/smoothing_sweep_heldout.csv`](traning/results/smoothing_sweep_heldout.csv), [`traning/ml/smoothing.py`](traning/ml/smoothing.py), and [`main.py`](main.py).
- Optional command threshold: `--gesture-command-threshold` or detector `--command-threshold`; default `None`, which means use the display threshold, in [`main.py`](main.py) and [`gesture/gesture_detector.py`](gesture/gesture_detector.py).
- `--require-raw-agree` is **not implemented as a live runtime flag**. It exists only as an analysis condition in [`traning/ml/make_confusion_matrices.py`](traning/ml/make_confusion_matrices.py). UNKNOWN: ask the user before adding it to runtime.
- ML labels: `Open Palm`, `Fist`, `none` in [`traning/models/metadata.json`](traning/models/metadata.json). Application-level rejection label: `Unknown` in [`traning/ml/ml_classifier.py`](traning/ml/ml_classifier.py) and [`traning/ml/onnx_classifier.py`](traning/ml/onnx_classifier.py).
- Commands: Open Palm -> `pickup`; Fist -> `drop`; Unknown -> no command in [`traning/ml/gesture_callback.py`](traning/ml/gesture_callback.py).
- Label convention: Open Palm means a deliberate held open-palm command; a relaxed open hand is `none`. Group-level geometric relabeling changed this convention and reduced viewed-test accuracy from 93.55% to 67.41%, while none-to-gesture error rose from 13.47% to 77.09% in [`traning/results/audited/retrain_metrics.json`](traning/results/audited/retrain_metrics.json). Keep the accepted model.

## 4. TARGET DEVICE FACTS — ALL TO VERIFY ON DEVICE

- Original Jetson Nano 4 GB — **to verify on device**.
- JetPack 4.6.x / L4T 32.7.x / Ubuntu 18.04 — **to verify on device**.
- System Python 3.6, CUDA 10.2, TensorRT 8.2.x — **to verify on device**.
- NVIDIA PyTorch wheel around 1.10 — **to verify on device**.
- Community MediaPipe build and JetPack-compatible PyCUDA — **to verify on device**.
- **USER'S PI CAMERA MODEL = UNKNOWN: ask the user.** Pi Camera v2 / IMX219 is the straightforward CSI path on JetPack 4.6; otherwise start with a USB webcam.
- Risks: no official MediaPipe aarch64 wheel for Python 3.6; landmark shift between laptop MediaPipe 0.10.21 and the Nano build; MediaPipe dominates pipeline time; TensorRT 8.2 requires binding-index `execute_v2`; ONNX must remain IR 7/opset 13; Python syntax minima are documented in [`traning/ml/README_ML.md`](traning/ml/README_ML.md).

## 5. NANO WORK ORDER

Run from the repository root unless a step says `cd traning`. Save all measured output under `traning/results/jetson/`. Ask before each decision point and before power changes.

### a. Environment and power mode

- [ ] Create the result directory and capture the environment:
  ```bash
  mkdir -p traning/results/jetson
  bash traning/jetson/check_env.sh 2>&1 | tee traning/results/jetson/env.txt
  ```
- [ ] **Ask the user before changing power mode**, then run:
  ```bash
  bash traning/jetson/power_mode.sh 0 2>&1 | tee traning/results/jetson/power.txt
  ```

### b. MediaPipe smoke test — DECISION POINT

- [ ] Start with USB; do not assume CSI compatibility:
  ```bash
  cd traning
  python3 jetson/mediapipe_smoke_test.py --camera-source usb --camera-index 0 --duration 30 2>&1 | tee results/jetson/mediapipe_usb.txt
  ```
- [ ] If MediaPipe cannot run, **stop and ask the user** to choose one: community wheel, Docker for L4T, or landmark detection on the laptop with commands sent to the Nano. Do not improvise.

### c. Record and evaluate a Nano validation session — DECISION POINT

- [ ] Ask for the user's go-ahead, then record all three classes for about two minutes using the Nano's MediaPipe:
  ```bash
  cd traning
  python3 -m ml.collect_dataset --camera 0 --output data/jetson_validation_session.csv
  python3 -m ml.collect_dataset --summary --output data/jetson_validation_session.csv | tee results/jetson/validation_counts.txt
  ```
- [ ] Evaluate the accepted model without retraining. PyTorch must use the NVIDIA wheel; ONNX is optional:
  ```bash
  python3 -m ml.benchmark_models --data data/jetson_validation_session.csv --skip-pipeline --timed-runs 1000 --output results/jetson/validation_backend_metrics.csv --details-output results/jetson/validation_details.json --environment-output results/jetson/validation_environment.json
  sed -i 's/^laptop,/jetson,/' results/jetson/validation_backend_metrics.csv
  ```
- [ ] Compare per-class results with [`traning/results/metrics.json`](traning/results/metrics.json) and report possible landmark shift. Do not tune.

### d. Mock pipeline on Nano

- [ ] PyTorch backend:
  ```bash
  cd traning
  python3 -m ml.mock_robot_pipeline --camera-source usb --camera 0 --backend pytorch --confidence-threshold 0.80 --smoothing-window 7 --hand-lost-frames 3 --min-hold-ms 300 2>&1 | tee results/jetson/mock_pytorch.txt
  ```
- [ ] ONNX only if a compatible runtime is installable:
  ```bash
  python3 -m ml.mock_robot_pipeline --camera-source usb --camera 0 --backend onnx --confidence-threshold 0.80 --smoothing-window 7 --hand-lost-frames 3 --min-hold-ms 300 2>&1 | tee results/jetson/mock_onnx.txt
  ```

### e. Build and verify TensorRT engines on the Nano

- [ ] FP32 and FP16 with complete logs:
  ```bash
  cd traning
  python3 -m ml.build_engine --trtexec --onnx models/gesture_classifier.onnx --engine models/gesture_classifier_fp32.engine --workspace 256 --timing-output results/jetson/trtexec_fp32.txt
  python3 -m ml.build_engine --trtexec --onnx models/gesture_classifier.onnx --engine models/gesture_classifier_fp16.engine --workspace 256 --fp16 --timing-output results/jetson/trtexec_fp16.txt
  ```
- [ ] Compare accepted ONNX and TensorRT predictions on exactly the same saved Nano-validation landmarks. Required agreement: 100%. Save to `traning/results/jetson/tensorrt_parity.json`. UNKNOWN: the repository does not yet contain a batch parity CLI for TensorRT; implement it as a new Jetson-only script without modifying accepted model files.

### f. Jetson benchmark

- [ ] Benchmark classifier-only latency after 100 warm-ups and at least 1,000 timed runs; run the same recorded video five times in seed-42 shuffled order; collect RSS, GPU memory via `tegrastats`, and power mode:
  ```bash
  cd traning
  tegrastats --interval 1000 --logfile results/jetson/tegrastats.txt & echo $! > results/jetson/tegrastats.pid
  python3 -m ml.benchmark_models --data data/jetson_validation_session.csv --video results/benchmark_input.avi --duration 30 --repetitions 5 --timed-runs 1000 --output results/benchmark_jetson.csv --details-output results/jetson/benchmark_details.json --environment-output results/benchmark_environment_jetson.json
  sed -i 's/^laptop,/jetson,/' results/benchmark_jetson.csv
  kill "$(cat results/jetson/tegrastats.pid)"
  ```
- [ ] Confirm all `results/benchmark_jetson.csv` rows have `device=jetson`. Do not merge them into laptop rows.

### g. CSI camera only after camera model confirmation

- [ ] If and only if the camera is Pi Camera v2 / IMX219:
  ```bash
  cd traning
  python3 jetson/mediapipe_smoke_test.py --camera-source csi --sensor-id 0 --duration 30 2>&1 | tee results/jetson/mediapipe_csi.txt
  python3 -m ml.mock_robot_pipeline --camera-source csi --sensor-id 0 --backend pytorch 2>&1 | tee results/jetson/mock_csi.txt
  ```

### h. Physical hardware — ONLY AFTER a–g PASS

- [ ] Ask for explicit user authorization. Confirm emergency stop, low speed, range limits, unloaded arm, clear workspace, and interface details.
- [ ] Repeat mock behaviours on hardware: held gesture emits once; no hand emits nothing; two hands emit nothing; no-hand re-arms; Open Palm/Fist mapping is correct.
- [ ] Save commands, limits, emergency-stop check, and gesture-to-motion response-time measurements under `traning/results/jetson/hardware/`.

### i. Update reports after every completed step

```bash
cd traning
python3 -m ml.make_report
```

Update Jetson LaTeX sections only with measured values. Do not replace pending entries with expectations.

## 6. HOW TO REPORT BACK

After every step, report: exact command, key output, saved file paths, anything surprising, and the next proposed step. Ask for the user's go-ahead at decision points **b, c, and h**, and before changing power mode. If a step fails, paste the exact error, list what was tried, and propose at most two options. Do not silently work around failures.

## 7. KNOWN FINDINGS TO REMEMBER

- Accepted final viewed-test result: 93.55% accuracy, macro F1 0.935; confusion matrix `[[612,1,15],[2,626,19],[41,46,559]]` from [`traning/results/metrics.json`](traning/results/metrics.json).
- Rule-based baseline: 67.05% accuracy and macro F1 0.623 from [`traning/results/metrics.json`](traning/results/metrics.json). Gestures-only accuracy was 91.29% rule-based versus 97.10% ONNX/PyTorch from [`traning/results/benchmark_laptop.csv`](traning/results/benchmark_laptop.csv). The rule-based classifier has no true learned `none` class.
- Validation false-trigger rate was 2.11% at threshold 0.80 / N=7 from [`traning/results/smoothing_sweep_heldout.csv`](traning/results/smoothing_sweep_heldout.csv); viewed-test smoothed false-trigger rate was 6.19% from [`traning/results/benchmark_laptop.csv`](traning/results/benchmark_laptop.csv). Validation was optimistic.
- Re-arm bug: classified `Unknown` gaps re-armed held gestures; fixing it reduced held session-1 commands from 10 to 3. Current command examples and timeline are in [`traning/results/command_metrics.json`](traning/results/command_metrics.json). These command metrics use only two real gesture segments and are examples, not robust rates.
- Session-one false command near frame 1288 was smoothing lag: instantaneous probabilities were Open Palm 0.63%, Fist 0.004%, none 99.37%. Viewed-test false command near frame 614 was genuine ambiguity: Fist probability 99.82%. Source: [`traning/results/false_command_frames/inspection.csv`](traning/results/false_command_frames/inspection.csv).
- Laptop classifier mean latency: rule-based 0.0078 ms, PyTorch 0.1383 ms, ONNX 0.0555 ms. Recorded-video pipeline means: 36.03 ms, 36.32 ms, and 35.81 ms, respectively. MediaPipe means were about 35 ms, so classifier cost was negligible and no end-to-end backend speed claim is supported. Source: [`traning/results/benchmark_laptop.csv`](traning/results/benchmark_laptop.csv).
- Audited relabel candidate was rejected: viewed-test accuracy 67.41% versus accepted 93.55%; none-to-gesture error 77.09% versus 13.47%. Source: [`traning/results/audited/retrain_metrics.json`](traning/results/audited/retrain_metrics.json).
- V1 values are traceable only to the earlier run log artifact: 85.37% accuracy, macro F1 0.852, and stored matrix in [`traning/results/v1_earlier_run_metrics.json`](traning/results/v1_earlier_run_metrics.json).

## 8. FILE MAP AND REPRODUCTION COMMANDS

| Path | Purpose |
|---|---|
| [`traning/ml/`](traning/ml/) | Collection, preprocessing, training, inference, smoothing, benchmarks, reports, TensorRT stubs. |
| [`traning/jetson/`](traning/jetson/) | Environment, power, smoke-test scripts, runbook, and handoff checker. |
| [`traning/models/`](traning/models/) | Accepted models; `models/audited/` is rejected and must not be deployed. |
| [`traning/results/`](traning/results/) | Saved laptop metrics, replays, inspections, and future `results/jetson/` outputs. |
| [`traning/report/`](traning/report/) | FYP report data package and compiled PDF. |
| [`traning/report/latex/`](traning/report/latex/) | LaTeX sources, generated macros, build scripts, and compiled `main.pdf`. |
| [`docs/`](docs/) | Documentation index and future project notes. |
| [`traning/data/`](traning/data/) | Original collector/test CSVs plus audited copy. Fresh-test access is forbidden without authorization. |

Commands:

```bash
# Existing project tests (from repository root)
python -m pytest tests -q

# ML tests (from traning, laptop virtual environment)
.venv/Scripts/python.exe -m unittest discover -s tests -p 'test_*.py' -v

# Accepted training pipeline -- do not run on Jetson unless explicitly instructed
python -m ml.train_classifier
python -m ml.export_onnx

# Laptop/Jetson benchmark framework
python -m ml.benchmark_models --help

# Report data and matrices
python -m ml.make_confusion_matrices
python -m ml.make_report

# LaTeX build
cd report/latex
./build.ps1
```

## 9. OPEN QUESTIONS FOR THE USER

1. Pi camera model? **UNKNOWN: ask the user.**
2. Arm interface: serial, ROS, GPIO, direct PCA9685, or another interface? **UNKNOWN: ask the user.**
3. Physical speed limits, joint/range limits, and emergency-stop mechanism? **UNKNOWN: ask the user.**
4. Nano power supply rating and active/passive cooling? **UNKNOWN: ask the user.**
5. Is a USB webcam available for the first smoke test? **UNKNOWN: ask the user.**
6. Dataset subject/background/lighting counts? **UNKNOWN: ask the user.**
7. Final project deadline? **UNKNOWN: ask the user.**

## 10. SESSION LOG

The next agent must append one row after every step.

| Date/time | Step | Exact command | Result | Saved files |
|---|---|---|---|---|
|  |  |  |  |  |
