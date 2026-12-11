#!/usr/bin/env bash
# Model files for the Rust importer in crates/perception/model/ (not committed).
# Needs python3 with `onnx` and `numpy` (pip install onnx numpy) and network access to huggingface.co for the segmentation model.
#  1. depth: fp32 copies (196 and 266 px) of the shipped (fp16-weight) Depth Anything V2 metric outdoor models
#  2. segmentation: SegFormer-B0 fine-tuned on Cityscapes (Xenova ONNX export, pinned revision and checked sha256), fixed-shape copies
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p crates/perception/model
# the four conversions are independent: run them side by side and fail if one fails
pids=()
for n in 196 266; do
  for scene in outdoor indoor; do
    python3 tools/convert_weights_f32.py web/models/metric_${scene}_$n.onnx crates/perception/model/metric_${scene}_$n.onnx & pids+=($!)
  done
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ "$fail" = 0 ] || { echo "converting a depth model failed"; exit 1; }

REV=64e537ca2bf6bf2afc13727ee6bb61cfca9e1048
SHA=142427caa45a47d57d5bd23b62c3bfc852fa7df0c6c2291c5ef34f581fa406bf
RAW=crates/perception/model/segformer_cityscapes_b0_dynamic.onnx
if [ ! -f "$RAW" ]; then
  curl -sSL --retry 5 -o "$RAW" "https://huggingface.co/Xenova/segformer-b0-finetuned-cityscapes-1024-1024/resolve/$REV/onnx/model.onnx"
fi
echo "$SHA  $RAW" | sha256sum -c -
python3 tools/make_seg_models.py "$RAW" crates/perception/model
