#!/usr/bin/env bash
# fp32 copy of the shipped (fp16-weight) depth model for the Rust importer: crates/perception/model/*.onnx (not committed).
# Needs python3 with `onnx` and `numpy` (pip install onnx numpy).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 spikes/burn-depth/convert_weights_f32.py web/models/metric_outdoor_196.onnx crates/perception/model/metric_outdoor_196.onnx
