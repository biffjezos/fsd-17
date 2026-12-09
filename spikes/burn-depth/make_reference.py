#!/usr/bin/env python3
"""Reference input/output of the ONNX model (onnxruntime) for the spike to compare against.

    python3 make_reference.py model.onnx frame.jpg outdir

Writes outdir/in.f32 (1x3x196x196, ImageNet-normalised, as the app feeds it) and outdir/out.f32 (the model's depth).
"""
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

model, image, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
bgr = cv2.imread(image)
x = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (196, 196), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
x = ((x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)).transpose(2, 0, 1)[None]
y = ort.InferenceSession(model, providers=["CPUExecutionProvider"]).run(None, {"image": x.astype(np.float32)})[0]
x.astype(np.float32).tofile(os.path.join(out, "in.f32"))
y.astype(np.float32).tofile(os.path.join(out, "out.f32"))
print("depth range", float(y.min()), float(y.max()))
