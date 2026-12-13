# Jetson Nano Runbook — Steps a–g Only

This runbook contains no physical-arm commands. Run from the repository root unless a block begins with `cd traning`. Ask before changing power mode. Save measured results only under `traning/results/jetson/` or the explicitly named Jetson benchmark files.

## a. Check environment and power mode

```bash
mkdir -p traning/results/jetson
bash traning/jetson/check_env.sh 2>&1 | tee traning/results/jetson/env.txt
```

Ask the user before the next command:

```bash
bash traning/jetson/power_mode.sh 0 2>&1 | tee traning/results/jetson/power.txt
```

## b. MediaPipe smoke test — USB first

```bash
cd traning
python3 jetson/mediapipe_smoke_test.py \
  --camera-source usb \
  --camera-index 0 \
  --duration 30 \
  2>&1 | tee results/jetson/mediapipe_usb.txt
```

If MediaPipe fails, stop and ask the user to choose: community wheel, Docker for L4T, or laptop landmark detection with commands sent to the Nano.

## c. Record and evaluate a Nano validation session

Ask for the user's go-ahead first.

```bash
cd traning
python3 -m ml.collect_dataset \
  --camera 0 \
  --output data/jetson_validation_session.csv

python3 -m ml.collect_dataset \
  --summary \
  --output data/jetson_validation_session.csv \
  | tee results/jetson/validation_counts.txt

python3 -m ml.benchmark_models \
  --data data/jetson_validation_session.csv \
  --skip-pipeline \
  --timed-runs 1000 \
  --output results/jetson/validation_backend_metrics.csv \
  --details-output results/jetson/validation_details.json \
  --environment-output results/jetson/validation_environment.json

sed -i 's/^laptop,/jetson,/' results/jetson/validation_backend_metrics.csv
```

Do not retrain. Compare per-class metrics with `results/metrics.json` and report possible MediaPipe landmark shift.

## d. Mock pipeline

PyTorch:

```bash
cd traning
python3 -m ml.mock_robot_pipeline \
  --camera-source usb \
  --camera 0 \
  --backend pytorch \
  --confidence-threshold 0.80 \
  --smoothing-window 7 \
  --hand-lost-frames 3 \
  --min-hold-ms 300 \
  2>&1 | tee results/jetson/mock_pytorch.txt
```

ONNX, only if a compatible runtime is installable:

```bash
python3 -m ml.mock_robot_pipeline \
  --camera-source usb \
  --camera 0 \
  --backend onnx \
  --confidence-threshold 0.80 \
  --smoothing-window 7 \
  --hand-lost-frames 3 \
  --min-hold-ms 300 \
  2>&1 | tee results/jetson/mock_onnx.txt
```

## e. Build TensorRT engines on the Nano

```bash
cd traning
python3 -m ml.build_engine \
  --trtexec \
  --onnx models/gesture_classifier.onnx \
  --engine models/gesture_classifier_fp32.engine \
  --workspace 256 \
  --timing-output results/jetson/trtexec_fp32.txt

python3 -m ml.build_engine \
  --trtexec \
  --onnx models/gesture_classifier.onnx \
  --engine models/gesture_classifier_fp16.engine \
  --workspace 256 \
  --fp16 \
  --timing-output results/jetson/trtexec_fp16.txt
```

Implement a new Jetson-only parity runner if needed. Compare TensorRT and accepted ONNX predictions on identical saved validation landmarks. Save `results/jetson/tensorrt_parity.json`; required argmax agreement is 100%.

## f. Benchmark the Nano

```bash
cd traning
tegrastats --interval 1000 --logfile results/jetson/tegrastats.txt &
echo $! > results/jetson/tegrastats.pid

python3 -m ml.benchmark_models \
  --data data/jetson_validation_session.csv \
  --video results/benchmark_input.avi \
  --duration 30 \
  --repetitions 5 \
  --timed-runs 1000 \
  --output results/benchmark_jetson.csv \
  --details-output results/jetson/benchmark_details.json \
  --environment-output results/benchmark_environment_jetson.json

sed -i 's/^laptop,/jetson,/' results/benchmark_jetson.csv
kill "$(cat results/jetson/tegrastats.pid)"
```

Verify every CSV row says `device=jetson`.

## g. CSI camera — only for confirmed Pi Camera v2 / IMX219

```bash
cd traning
python3 jetson/mediapipe_smoke_test.py \
  --camera-source csi \
  --sensor-id 0 \
  --duration 30 \
  2>&1 | tee results/jetson/mediapipe_csi.txt

python3 -m ml.mock_robot_pipeline \
  --camera-source csi \
  --sensor-id 0 \
  --backend pytorch \
  2>&1 | tee results/jetson/mock_csi.txt
```

Do not run CSI commands until the user confirms the camera model.

## After each completed step

```bash
cd traning
python3 -m ml.make_report
```

Append the exact command, result, and file paths to the session log in `JETSON_HANDOFF.md` and `AGENTS.md`.
