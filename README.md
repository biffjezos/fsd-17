# Full Space Drama 17 (FSD 17)

A phone camera on a bike (or in a hand, walking) turned into a live view of the surroundings. The goal is a scaled-down
version of the overhead "Reality View" in Tesla's FSD: learned vision networks read the camera picture, and a learned
model redraws the scene from a virtual camera above. FSD 17 runs in the browser of a mid-range Android phone, in Chrome,
without installing anything.

Live: <https://biffjezos.github.io/fsd-17/>

## Where it stands

| Stage | State |
|---|---|
| Recorder and replay (video, motion sensors and GPS on one clock) | done |
| Perception in Rust: depth and segmentation, live camera | done |
| Ego-motion (how the camera moved, without a gyroscope) | library and experimental setting; not accurate enough yet |
| Rolling top-down memory of the scene | built: the Render view draws it as coloured cells and boxes you can rotate and zoom; accuracy not yet measured on real rides |
| Learned overhead renderer | not started |

So today the app shows what the networks see and a rough 3D map built from them. The learned renderer that would redraw the scene realistically is the last stage.

## Examples

A phone video of a walk on a pavement beside a two-lane street (Input, Depth, Segmentation, then the Render view, which builds a map of the street from the pictures):

| Input | Depth | Segmentation | Render |
|---|---|---|---|
| ![camera picture](docs/img/walk-input.png) | ![depth, near to far](docs/img/walk-depth.png) | ![segmentation](docs/img/walk-segmentation.png) | ![render, seen from above](docs/img/walk-render.png) |

The map is rough: the street bends although the walk was straight (heading drift), the scale comes from the depth network and is only approximate,
and a picture takes about 5 s on a budget phone, so the map is built from few pictures. The Render view can be turned, tilted and zoomed with one or two fingers.

![render of the same walk, tilted, while playing](docs/img/walk-render-landscape.png)

A generated (synthetic) video of a walk in the woods, rendered the same way:

![render of a generated walk](docs/img/generated-walk-render.png)

## What the app does

One picture fills the screen; the speed from the GPS is at the top left, the menu at the top right.
The view selector at the bottom left shows the active view; a tap goes to the next one, a long press lists them all.

| View | Shows |
|---|---|
| Input | the camera picture or a video file |
| Depth | metric depth from one picture, coloured near to far |
| Segmentation | road, sidewalk, people, vehicles, vegetation and so on (19 street classes) |
| Map | OpenStreetMap around the device; one finger pans, two fingers zoom |
| Render | the overhead scene (placeholder grid for now) |
| Quiet | a dark clock with controls for a YouTube playlist, for when the screen should rest |

The menu holds the settings:

- **Model**: run on CPU or WebGPU; CPU threads (all cores or half); depth size (Phone 196 px, Standard 266 px); depth scene (outdoors or indoors, downloads only that network); segmentation size (Phone or Standard); what runs while the camera is on.
- **Input**: camera or a video file from the phone.
- **Display**: speed on or off, km/h or mph; full screen.
- **Motion** (experimental): estimates how the camera turns and moves from consecutive pictures.
- **Development** (a switch, off by default): when on, the status line shows timings and counters, and the pane lists raw messages, statistics (timings, memory, GPS, device) with Copy buttons, the experimental Motion setting and the controls for training the small ground model (not built yet).
- **About**: build id, WebGPU and the project.

There are no URL parameters; every setting is a button. Nothing is uploaded. The only outside requests are the map tiles
(OpenStreetMap), the playlist (YouTube, Quiet view only) and the one-time download of the network weights from the same site.

## How it works

Everything except the HTML is Rust compiled to WebAssembly. The page is static markup (Bootstrap 5 styles and icons, no Bootstrap
script) plus a single line that loads the Rust module.

**Networks.** Both run in [burn](https://burn.dev), imported from ONNX when the app is built, so the same code runs on the CPU
(SIMD, multi-threaded) or on the GPU through WebGPU.
- Depth: Depth Anything V2, metric, small. Four variants (outdoor or indoor scene, 196 or 266 px input), about 57 MB each; only the chosen one is downloaded.
- Segmentation: SegFormer-B0 trained on Cityscapes, two input sizes (192x384 and 384x768, each also for portrait pictures) sharing one 14 MB weight file.

**Two builds, one page.** WebGPU and shared-memory threads cannot be combined in one WebAssembly module, so there are two:
a multi-threaded CPU build and a single-threaded build with WebGPU. The loader picks one from the saved setting. Threads need a
cross-origin isolated page, which GitHub Pages cannot provide on its own: a small service worker (also Rust) adds the required headers.
That is why the very first visit reloads once.

**Responsiveness.** In the threaded build a network pass runs on a pool thread, so the screen and the camera loop keep running while a frame is processed.

**Ego-motion** (`crates/core/src/ego.rs`). Image corners are tracked between pictures (pyramidal Lucas-Kanade), lifted to 3D with the
depth network, and a robust Gauss-Newton fit gives the camera's rotation and translation. Gravity from the accelerometer corrects pitch and
roll; GPS speed can set the metric scale. Measured on rendered clips with exact depth it works; with the real network's depth and real phone
footage the drift is still too large, which is why it stays an experimental setting.

**Cutter** (`web/cutter.html`): pick a video, set a start and an end, cut and save the piece (for trimming long rides into test clips). The browser cannot cut without re-encoding, so the piece is played and recorded again: a 30 s cut takes 30 s and has no sound.

**Recorder and Replay** (`web/recorder.html`, `web/replay.html`, separate pages). The recorder saves video, accelerometer, orientation and GPS on one
clock; replay measures image motion from a video and compares it with the logged sensors. They produce the test material for ego-motion.

## Build

```sh
rustup target add wasm32-unknown-unknown
pip install onnx numpy
./tools/prepare_models.sh        # fp32 copies of the depth models, downloads the segmentation model (not committed)
./tools/build_perception.sh      # builds both wasm packages and the weight files into web/ (not committed)
./tools/build_web.sh             # recorder and replay
cargo test --workspace
```

`wasm-bindgen` must match the version in `Cargo.lock`; a `wasm-opt` on the path is used when present. GitHub Pages builds and
publishes everything from the `dev` branch (`.github/workflows/pages.yml`).

Tests run in headless Chromium with a fake camera (`tools/test_*.mjs`, `tools/check_layout.mjs`); oracle checks for ego-motion use rendered
clips with exact poses (`tools/check_ego_oracle.sh`). Checks that need a real phone are listed in `TESTS.md`.

## Repository

| Path | Contents |
|---|---|
| `web/` | the pages (`index.html` is the app), service worker loader, vendored Bootstrap, source ONNX models |
| `crates/perception` | the app: networks, camera, views, settings (own workspace) |
| `crates/core` | shared code: ride log, image motion, ego-motion, field-of-view helpers |
| `crates/recorder` | recorder and replay pages |
| `crates/sw` | the service worker logic |
| `tools/` | build scripts, tests, oracle and model tools |
| `CLAUDE.md` | decisions and measurements, for whoever continues the work |
