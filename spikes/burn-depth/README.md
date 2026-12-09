# Spike: Depth Anything V2 in pure Rust (burn), CPU and WebGPU

Question: can Rust alone, without onnxruntime and without JavaScript in the compute path, run the depth network on a CPU
backend **and** on WebGPU in a browser, with one code base?

Answer (9 Dec 2026, one 196x196 frame, indoor metric model): yes, and the output matches onnxruntime.

| Path | max abs diff vs onnxruntime | time / frame |
|---|---|---|
| native Rust CPU (burn `flex`), 4 cores | 2e-5 | 450 ms (onnxruntime native: 73 ms) |
| wasm Rust CPU, headless Chromium | 1e-5 | about 2.0 s, single thread (onnxruntime-web was about 1 s) |
| wasm Rust WebGPU, headless Chromium | 2e-5 | 28-34 s: **SwiftShader software emulation of a GPU, not a speed measure** |

What was and was not shown:

- `burn-onnx` imported the whole graph (776 nodes, a DINOv2-S backbone and a DPT head) without unsupported operators.
- The shipped ONNX stores all 275 weight tensors as fp16 with a `Cast` to fp32 after each. A WebGPU adapter without
  `shader-f16` (SwiftShader, possibly some phones) cannot compile those cast kernels and the output is wrong. Converting the
  initialisers to fp32 fixes it (`convert_weights_f32.py`). For the app: expand fp16 to fp32 on the CPU while loading, so the
  download stays about 49 MB.
- Real GPU speed was **not** measured (no GPU in the sandbox).
- The int8 SegFormer model was not tried.

## Reproduce

```sh
python3 -m venv .venv && .venv/bin/pip install onnx onnxruntime numpy opencv-python-headless
# 1. fp32 copy of the model (the importer reads src/model/*.onnx)
.venv/bin/python convert_weights_f32.py ../../web/models/metric_indoor_196.onnx src/model/metric_indoor_196.onnx
# 2. reference input/output from onnxruntime for one frame
.venv/bin/python make_reference.py ../../web/models/metric_indoor_196.onnx some_frame.jpg web
# 3. build, bind, serve web/ (with metric_indoor_196.bpk from target/.../out/model/ and in.f32 / out.f32), open in Chromium
cargo build --release --target wasm32-unknown-unknown
wasm-bindgen target/wasm32-unknown-unknown/release/burn_depth_spike.wasm --target web --out-dir web --no-typescript
```

The page has one button per backend (no URL parameters).
