# Reproduce the report package

Run from `traning`:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
.venv\Scripts\python.exe -m ml.make_report
```

Inputs are `data/gesture_dataset.csv`, `data/test_session.csv`, `models/gesture_classifier.pth`, `models/gesture_classifier.onnx`, `models/metadata.json`, and saved files under `results/`. `data/fresh_test_session.csv` is explicitly not read.

- Seed: 42
- Python: 3.10.0
- NumPy: 1.26.4
- PyTorch: 2.5.1+cpu
- ONNX Runtime: 1.20.1
- Diagnostic histories: rerun for 22 epochs with seed 42 because per-epoch logs were absent.
- Jetson target constraints are documented as risks and remain to verify on device.
