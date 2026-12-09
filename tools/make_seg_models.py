#!/usr/bin/env python3
"""Fixed-shape copies of the Cityscapes SegFormer-B0 ONNX for the burn importer (it needs static shapes).
   python3 tools/make_seg_models.py <model.onnx> <outDir>
Writes seg_cs_<h>x<w>.onnx for the four input sizes the Perception page offers (phone and standard tier, landscape and portrait)."""
import sys
import onnx
from onnx import shape_inference

SIZES = [(192, 384), (384, 192), (384, 768), (768, 384)]
src, out = sys.argv[1], sys.argv[2]
for h, w in SIZES:
    m = onnx.load(src)
    for i in m.graph.input:
        d = i.type.tensor_type.shape.dim
        d[0].dim_value, d[1].dim_value, d[2].dim_value, d[3].dim_value = 1, 3, h, w
    for o in m.graph.output:
        d = o.type.tensor_type.shape.dim
        d[0].dim_value, d[1].dim_value, d[2].dim_value, d[3].dim_value = 1, 19, h // 4, w // 4
    m = shape_inference.infer_shapes(m)
    onnx.save(m, f"{out}/seg_cs_{h}x{w}.onnx")
    print("wrote", f"{out}/seg_cs_{h}x{w}.onnx")
