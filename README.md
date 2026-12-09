# Full Space Drama 17 (FSD 17)

A phone on a bike (or in a hand, walking) → a live top-down 3D view of the surroundings, inspired by Tesla FSD v15's
"Reality View". Rust everywhere except the HTML for the UI. Compute runs on WebGPU when there is a GPU and on the CPU
otherwise, from the same Rust code, and gets faster when you give it a better GPU.

**Status: step 1 of 5.** Only the ride recorder exists. See `CLAUDE.md` for the plan, the decisions and what has been measured.
The previous photogrammetry app is kept in git under the tag `legacy-v1`.

## Record a ride

1. Open the page over HTTPS (GitHub Pages, or any HTTPS host; camera and sensors need a secure context) in Chrome on Android.
2. Mount the phone, press **Start**, allow camera, motion sensors and location.
3. Ride. **Mark** drops a labelled timestamp (use it before a pan, a stop, a turn).
4. Press **Stop**, then tap both links to save the video and the sensor log. They belong together.

Nothing is uploaded: the page makes no network requests after it loads.

Please include in one test ride: straight riding, a few left and right pans of the phone, and a stop.

## Check a recording

```sh
cargo run -p birdseye-core --bin logcheck -- ride-YYYYMMDD-HHMMSS.jsonl
# the same report is shown on the recorder page after Stop, and for any saved .jsonl via "Check a saved sensor log"
```

prints, per stream (IMU, orientation, video frames, GPS): count, rate, gaps, backwards timestamps, delivery latency, frames
the browser skipped, whether GPS carries speed, and your marks and warnings.

## Build and test

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version "$(grep -A1 'name = "wasm-bindgen"' Cargo.lock | grep version | cut -d'"' -f2)"
./tools/build_web.sh                     # writes web/pkg (not committed)
cargo test --workspace
# end-to-end in headless Chromium with a fake camera (needs node + playwright, ffmpeg, ffprobe):
ffmpeg -i some_clip.mp4 -vf "fps=30,scale=640:480" -pix_fmt yuv420p fake.y4m
node tools/test_recorder.mjs fake.y4m out 8 && python3 tools/check_recording.py out
```

## Layout

| Path | What |
|---|---|
| `crates/core` | Browser-free shared code: the ride log format (`log.rs`, unit-tested) and the `logcheck` tool |
| `crates/recorder` | The recorder, Rust compiled to wasm; `web/index.html` is static markup only |
| `tools/` | Build script, the browser test, the recording checker, and the model export scripts |
| `spikes/burn-depth` | Feasibility spike: Depth Anything in pure Rust on CPU and WebGPU (results in its README) |
| `web/models` | ONNX models from the previous app (depth, segmentation); not used yet |
