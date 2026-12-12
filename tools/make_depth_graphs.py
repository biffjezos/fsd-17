#!/usr/bin/env python3
"""Makes the depth network files the page stores: the GRAPH of a Depth Anything V2 metric network for one input size, without its weights.

The weights are not ours, so they are not stored with the page: the page downloads the original `model.safetensors` from Hugging Face
(see tools/build_perception.sh, `weights.json`) and the graph file says which tensor of it belongs to which graph weight.

Input: a fixed-size fp32 ONNX export of the checkpoint (torch.onnx.export of `DepthAnythingForDepthEstimation`, opset 17, then onnxruntime's
basic graph optimisation to fold the position-embedding arithmetic) and the checkpoint's model.safetensors.
Output: the same graph with every weight that equals a checkpoint tensor removed, and two metadata entries
  fsd.weights  the name of the weights file in weights.json
  fsd.map      one line per removed weight: <graph name> TAB <safetensors key> TAB <1 when the graph has the tensor transposed>
What stays in the file are tensors that are derived from the weights for this input size (the interpolated position embedding) and shape constants.

  tools/make_depth_graphs.py <exported fp32 .onnx> <model.safetensors> <weights name> <out .onnx>
"""
import hashlib, sys
import numpy as np
import onnx
from onnx import numpy_helper
from safetensors import safe_open

src, st_path, wname, out = sys.argv[1:5]
m = onnx.load(src)
sf = safe_open(st_path, "np")
tensors = {k: sf.get_tensor(k).astype(np.float32) for k in sf.keys()}
h = lambda a: (a.shape, hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest())
index = {}
for k in sorted(tensors):
    index.setdefault(h(tensors[k]), []).append((k, False))
    if tensors[k].ndim == 2:
        index.setdefault(h(tensors[k].T), []).append((k, True))
lines, keep, kept_elems, removed_elems = [], [], 0, 0
for t in m.graph.initializer:
    a = numpy_helper.to_array(t)
    hit = None
    if a.dtype == np.float32 and a.size >= 16:
        # the graph holds the tensor as it is, or transposed (a Linear layer's weight appears as its transpose in a MatMul)
        c = index.get(h(a))
        if c:
            hit = c[0]
    if hit is None:
        keep.append(t)
        kept_elems += a.size
    else:
        key, transposed_in_ckpt = hit
        # the graph's tensor equals ckpt[key] (as is) or ckpt[key].T; tell the page what to do to the checkpoint tensor
        lines.append(f"{t.name}\t{key}\t{1 if transposed_in_ckpt else 0}")
        removed_elems += a.size
big = [(t.name, int(np.prod(t.dims))) for t in keep if np.prod(t.dims) > 100000]
print(f"{src}: {len(lines)} weights taken from the checkpoint ({removed_elems/1e6:.1f} M values), {len(keep)} tensors kept ({kept_elems/1e6:.2f} M values); large kept: {big}")
unused = set(tensors) - {l.split("\t")[1] for l in lines}
print("checkpoint tensors the graph does not use:", len(unused))
del m.graph.initializer[:]
m.graph.initializer.extend(keep)
names = {t.name for t in keep}
inputs = [i for i in m.graph.input if i.name not in {l.split("\t")[0] for l in lines}]
del m.graph.input[:]
m.graph.input.extend(inputs)
for k, v in (("fsd.weights", wname), ("fsd.map", "\n".join(lines))):
    e = m.metadata_props.add(); e.key = k; e.value = v
onnx.save(m, out)
import os
print("wrote", out, os.path.getsize(out), "bytes")
