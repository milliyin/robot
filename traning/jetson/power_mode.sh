#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-0}"
echo "Setting nvpmodel mode ${MODE}"
sudo nvpmodel -m "${MODE}"
echo "Enabling jetson_clocks"
sudo jetson_clocks
echo "Current power mode"
sudo nvpmodel -q --verbose
echo "Clock status"
sudo jetson_clocks --show
