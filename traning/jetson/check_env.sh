#!/usr/bin/env bash
set -u

echo "=== L4T ==="
cat /etc/nv_tegra_release 2>/dev/null || echo "L4T release file not found"
echo "=== JetPack packages ==="
dpkg-query --show 'nvidia-jetpack' 'nvidia-l4t-core' 2>/dev/null || true
echo "=== OS ==="
cat /etc/os-release 2>/dev/null || true
echo "=== Python ==="
python3 --version 2>&1 || true
echo "=== TensorRT ==="
python3 -c 'import tensorrt as trt; print(trt.__version__)' 2>&1 || echo "TensorRT Python unavailable"
echo "=== CUDA ==="
nvcc --version 2>&1 || cat /usr/local/cuda/version.txt 2>/dev/null || echo "CUDA version unavailable"
echo "=== PyTorch ==="
python3 -c 'import torch; print(torch.__version__)' 2>&1 || echo "PyTorch unavailable"
echo "=== MediaPipe ==="
python3 -c 'import mediapipe as mp; print(mp.__version__)' 2>&1 || echo "MediaPipe unavailable"
echo "=== Cameras ==="
ls -l /dev/video* 2>/dev/null || echo "No /dev/video devices"
echo "=== Argus camera service ==="
systemctl is-active nvargus-daemon 2>/dev/null || true
