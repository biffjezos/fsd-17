# Simplify an exported ONNX depth model and store its weights as fp16 (+Cast nodes): half the file size,
# compute stays fp32. Usage: python postprocess_onnx.py in.onnx out.onnx
import sys, numpy as np, onnx
from onnx import numpy_helper, helper, TensorProto
from onnxsim import simplify

src, dst = sys.argv[1], sys.argv[2]
m, ok = simplify(onnx.load(src))
assert ok, 'simplify failed'
g = m.graph
keep, casts = [], []
for init in g.initializer:
    if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= 64:
        h = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name + '_h16')
        keep.append(h)
        casts.append(helper.make_node('Cast', [h.name], [init.name], to=TensorProto.FLOAT, name=init.name + '_cast'))
    else:
        keep.append(init)
nodes = list(g.node)
del g.initializer[:]; g.initializer.extend(keep)
del g.node[:]; g.node.extend(casts + nodes)
onnx.save(m, dst)
print(dst, round(__import__('os').path.getsize(dst) / 1e6, 1), 'MB')
