# ML Gesture Classifier

This folder contains collection, preprocessing, training, ONNX export, inference,
smoothing, benchmarking, reporting, and Jetson TensorRT preparation tools.

## Laptop setup

From `traning`:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
```

The shared preprocessing translates landmarks to wrist origin, scales by wrist-to-
middle-finger MCP distance (landmarks 0 and 9), mirrors Left-hand x coordinates,
and returns 63 float32 values.

## Reproducible commands

```powershell
.venv\Scripts\python.exe -m ml.collect_dataset --camera 0
.venv\Scripts\python.exe -m ml.train_classifier
.venv\Scripts\python.exe -m ml.export_onnx
.venv\Scripts\python.exe -m ml.smoothing_sweep
.venv\Scripts\python.exe -m ml.command_metrics
.venv\Scripts\python.exe -m ml.benchmark_models --video results\benchmark_input.avi --duration 30 --repetitions 5
.venv\Scripts\python.exe -m ml.make_report
```

Do not evaluate `data/fresh_test_session.csv` until its use is explicitly approved.

## TensorRT on Jetson

Target constraints supplied for deployment; **every version remains to verify on device**:

- Hardware: **original Jetson Nano 4GB — to verify on device**
- OS: **Ubuntu 18.04 — to verify on device**
- L4T: **32.7.x — to verify on device**
- JetPack: **4.6.x — to verify on device**
- System Python: **3.6 — to verify on device**
- CUDA: **10.2 — to verify on device**
- TensorRT: **8.2.x — to verify on device**
- PyTorch: **NVIDIA Jetson wheel around 1.10 — to verify on device**
- MediaPipe: **community aarch64/Python 3.6 build — to verify on device**
- PyCUDA, cuDNN, OpenCV/GStreamer, and optional ONNX Runtime: **to verify on device**
- The exported model uses ONNX opset 13; parser support must be verified on the target TensorRT build.
- The exported model uses ONNX IR version 7.

These are deployment risks, not measured results. Package availability for Python 3.6,
especially ONNX Runtime and MediaPipe, is not established by laptop testing.

## Python compatibility audit

Vermin 1.9.2 reported these syntax minima:

| Module | Minimum Python syntax |
| --- | --- |
| `preprocessing.py` | 3.5 |
| `smoothing.py` | 3.6 |
| `command_gate.py` | 3.6 |
| `onnx_classifier.py` | 3.5 |
| `tensorrt_classifier.py` | 3.6 |
| `benchmark_models.py` | 3.6 |

The Jetson runtime modules avoid dataclasses, assignment expressions, PEP 604 union
syntax, built-in generic annotations, and postponed annotations. They are Python 3.6
syntax-compatible. The benchmark is also Python 3.6 syntax-compatible, but it is not
required for arm runtime. Runtime package wheels remain the unresolved constraint.

Build engines **on the Nano**, not on the laptop:

```powershell
python3 -m ml.build_engine --onnx models/gesture_classifier.onnx --engine models/gesture_classifier_fp32.engine
python3 -m ml.build_engine --onnx models/gesture_classifier.onnx --engine models/gesture_classifier_fp16.engine --fp16
python3 -m ml.build_engine --trtexec --onnx models/gesture_classifier.onnx --engine models/gesture_classifier_fp32.engine --workspace 256 --timing-output results/trtexec_fp32.txt
python3 -m ml.build_engine --trtexec --onnx models/gesture_classifier.onnx --engine models/gesture_classifier_fp16.engine --workspace 256 --fp16 --timing-output results/trtexec_fp16.txt
```

### CSI camera

The capture helper supports `--camera-source csi|usb|video`. USB remains the laptop
default. CSI uses `nvarguscamerasrc` for a Pi Camera v2 / IMX219:

```powershell
python3 jetson/mediapipe_smoke_test.py --camera-source csi --sensor-id 0
python3 -m ml.mock_robot_pipeline --camera-source csi --sensor-id 0 --backend onnx
```

## Jetson validation plan

Run in this order:

1. Run `jetson/check_env.sh`, `jetson/power_mode.sh`, then the 30-second MediaPipe smoke test.
2. Record a short validation session on the Nano using the Nano's MediaPipe build and evaluate the existing model. Compare it with laptop MediaPipe 0.10.21 to detect landmark distribution shift.
3. Build FP32 and FP16 TensorRT engines on the Nano; never copy a laptop engine.
4. Benchmark classifier-only ONNX Runtime, if installable, against TensorRT FP32/FP16.
5. Benchmark full-pipeline FPS, MediaPipe/classifier latency, RAM, GPU memory, and power mode.
6. Connect the physical arm only with speed/range limits and a tested emergency stop.

### Jetson TODO

- Verify the Nano model, JetPack, Python, CUDA, cuDNN, TensorRT, and PyCUDA versions.
- Build the engine on the Nano; do not copy a laptop-generated engine.
- Compare FP32 and FP16 accuracy, latency, and stability.
- Measure GPU utilization and GPU/RAM memory use.
- Test the Raspberry Pi/CSI camera pipeline.
- Connect the physical arm only after mock and simulation tests pass.
- Measure complete gesture-to-motion latency.
- Check joint, workspace, gripper, speed, and emergency-stop safety limits first.
- Confirm two-hand and no-hand behavior before enabling physical motion.

## Laptop/Jetson result separation

Never mix laptop and Jetson measurements. Every benchmark row must contain a `device`
column with `laptop` or `jetson`. Existing laptop results stay unchanged. Jetson and
TensorRT result rows/columns remain **pending** until measured on the Nano.

The TensorRT modules import cleanly on a laptop and raise explicit runtime errors
when TensorRT/PyCUDA are unavailable.
