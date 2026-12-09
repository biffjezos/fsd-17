#!/usr/bin/env python3
"""Rewrite every fp16 initialiser of an ONNX model as fp32 (the Cast nodes after them become no-ops).

    python3 convert_weights_f32.py in.onnx out.onnx

Needed because the GPU backend would otherwise have to run f16->f32 cast kernels, which need the `shader-f16` feature.
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

src, dst = sys.argv[1:3]
m = onnx.load(src)
n = 0
for init in m.graph.initializer:
    if init.data_type == TensorProto.FLOAT16:
        init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float32), init.name))
        n += 1
os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
onnx.save(m, dst)
print(f"converted {n} initialisers to fp32 -> {dst}")
