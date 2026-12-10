# Full Space Drama 17 (FSD 17)

A phone on a bike (or in a hand, walking) → a live top-down 3D view of the surroundings, inspired by Tesla FSD v15's
"Reality View". Rust everywhere except the HTML for the UI. Compute runs on WebGPU when there is a GPU and on the CPU
otherwise, from the same Rust code, and gets faster when you give it a better GPU.

**Status: steps 1 and 2 of 5 are done, step 3 (ego-motion) is started (estimator and oracle exist, accuracy with the real depth network is not good enough yet).** `CLAUDE.md` has the plan, the decisions and every measurement.
The previous photogrammetry app is kept in git under the tag `legacy-v1`.

| Plan step | State |
|---|---|
| 1. Recorder and Replay (video + IMU + GPS on one clock; rotation from the video) | done |
| 2. Perception in Rust (burn): depth and segmentation on CPU or WebGPU, live camera, phone and standard sizes | done (SIMD, threads and `wasm-opt` included) |
| 3. Ego-motion (rotation and travel without a gyro, using depth) | started: `crates/core/src/ego.rs` + rendered-clip oracle (`tools/check_ego_oracle.sh`); meets its limits with exact depth only roughly, misses the 3 deg / 10 s rotation limit with the real network's depth; not in the app |
| 4. Rolling top-down memory | not started |
| 5. Renderer (plain top-down first, then a learned overhead renderer) | not started |

## The app

`web/index.html` is the app (the site root opens it; the old `web/perception.html` is only a redirect): one picture fills the screen, the speed from the GPS is at the top left with the **camera switch** under it
(the label "Camera off" / "Live", or "Video paused" / "Playing" when the source is a video file: tap it to start and stop), the **view selector** is at the bottom left,
the status line is at the bottom and everything else is under the menu button at the top right.
The view selector shows only the active view; a tap goes to the next one (**Input**, **Depth**, **Segmentation**, **Map**; Render is greyed out until step 5), a long press opens all of them
(to the right in landscape, upwards in portrait). In the **Map** view (OpenStreetMap, centred on the device) one finger pans, two fingers zoom, and the centre button above the selector (enabled only there) re-centres on the device.
The menu is a split dialog: **Display** (speed on or off, km/h or mph), **Model** (CPU or WebGPU, CPU threads, depth size 196 or 266 px, segmentation size, what runs while the camera is on, preload),
**Input** (source Camera or Video file, a picture or a video from the phone), **Diagnostics** (the raw messages, each with a Copy button) and **About** (build id and statistics: durations, run times, load times, GPS, memory, device).
There are no URL parameters; every setting is a button. The look uses Bootstrap 5.3 styles and Bootstrap Icons only (copied unchanged into `web/vendor/bootstrap`, no Bootstrap JavaScript).
The Recorder (`web/recorder.html`) and Replay (`web/replay.html`) are separate pages, not linked from the app.

Measured so far (details in `CLAUDE.md`): on a budget Android phone the segmentation network takes 2.9 s per frame at the Phone size and 13.5 s at the Standard size,
the Standard size finds people and cars the Phone size misses; the outdoor depth network at 196 px is weak against laser ground truth and 266 px is better but about 2.6 times slower.
Tests that need a phone are listed in `TESTS.md`.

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

## Build the perception page

```sh
pip install onnx numpy && ./tools/prepare_models.sh      # fp32 ONNX copies and the segmentation model (not committed)
./tools/build_perception.sh                              # wasm + weights into web/pkg-perception (not committed)
node tools/test_perception.mjs picture.png cpu           # depth on a picture; add 1 for the 266 px network
node tools/test_segmentation.mjs picture.png cpu         # segmentation; add 1 for the Standard size
node tools/test_live.mjs camera.y4m depth 15             # live camera with a fake camera (depth, seg, both, camera)
node tools/test_threads.mjs picture.png                 # service worker + multi-threaded CPU build + fallback
node tools/check_layout.mjs outdir                       # no overflow / scrollbars at 5 screen sizes, selector direction
node tools/test_map_video.mjs clip.mp4 outdir            # map pan/zoom/centre with fake tiles, video source play/pause
```

GitHub Pages builds all of this from `dev` (`.github/workflows/pages.yml`); the site is https://biffjezos.github.io/fsd-17/web/.

## Build and test (recorder and core)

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
| `crates/recorder` | The recorder and the replay page, Rust compiled to wasm; `web/recorder.html` and `web/replay.html` are static markup only |
| `crates/perception` | The main screen: depth and segmentation networks (burn), live camera or video file, GPS speed and map, the settings dialog. Its own workspace; `web/index.html` is static markup only |
| `web/vendor/bootstrap` | Bootstrap 5.3 CSS and Bootstrap Icons, unchanged |
| `tools/` | Build scripts, the headless-browser tests, the recording checker, the model export scripts |
| `spikes/burn-depth` | Feasibility spike: Depth Anything in pure Rust on CPU and WebGPU (results in its README) |
| `web/models` | ONNX models from the previous app; the 196 and 266 px outdoor depth models are the source of the depth networks (not published by the site) |
