#!/usr/bin/env bash
# The model file that is not in the repository: SegFormer-B0 fine-tuned on Cityscapes (Xenova ONNX export), pinned revision, sha256 checked.
# It goes to crates/perception/model/ (not committed). The depth networks are in web/models/ already. The page reads ONNX files directly,
# for any input size, so nothing is converted or generated.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p crates/perception/model
REV=64e537ca2bf6bf2afc13727ee6bb61cfca9e1048
SHA=142427caa45a47d57d5bd23b62c3bfc852fa7df0c6c2291c5ef34f581fa406bf
RAW=crates/perception/model/segformer_cityscapes_b0.onnx
if [ ! -f "$RAW" ]; then
  curl -sSL --retry 5 -o "$RAW" "https://huggingface.co/Xenova/segformer-b0-finetuned-cityscapes-1024-1024/resolve/$REV/onnx/model.onnx"
fi
echo "$SHA  $RAW" | sha256sum -c -
