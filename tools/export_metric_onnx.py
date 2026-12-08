# Re-exports Depth-Anything-V2-Metric-Indoor-Small at a smaller fixed input size.
# Usage: python export_metric_onnx.py 266   (needs: torch transformers onnx onnxsim; model files in ./m/hf)
# Then: onnxsim.simplify() to remove Shape/Gather leftovers, and store weights as fp16 with Cast nodes
# (halves the file; compute stays fp32). See README "Models".
import torch, sys, time
from transformers import AutoModelForDepthEstimation
S = int(sys.argv[1])
m = AutoModelForDepthEstimation.from_pretrained('m/hf').eval()
class W(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x): return s.m(pixel_values=x).predicted_depth
x = torch.randn(1, 3, S, S)
with torch.no_grad():
    y = W(m)(x); print('torch out', y.shape, float(y.min()), float(y.max()))
    torch.onnx.export(W(m), x, f'm/metric_{S}.onnx', input_names=['image'], output_names=['depth'], opset_version=17, dynamo=False)
print('exported', S)
