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
| Ego-motion (how the camera moved, without a gyroscope) | experimental setting; not accurate enough on real footage yet |
| Memory of the scene | done as **photo surfaces**: every picture becomes a grid of about 26,000 samples joined into triangles (cut where the depth jumps); the Render view draws the last eight pictures from a camera you can orbit, on the graphics card (WebGPU) or the CPU, whichever is measured to be faster |
| Cleaning network | built and trained for 3,500 steps (the model is in `web/trained/`); it fills the holes (see below); it does not yet straighten or sharpen anything |
| Learned overhead renderer for what was never seen | not started |

The Render view is recognisable today (street, tram, cars, plant pots, people) and still rough: holes where nothing was seen, walls that smear along the viewing direction where the depth network is unsure, a ground that is only as sharp as the depth picture.
The failed attempts that led here are on [the history page](docs/HISTORY.md).

## Examples

Renders only (stills); the source videos are not part of this repository. The Render view builds the scene from a walking video while it plays and can be turned, tilted and zoomed:

| Seen from the camera's own place | Turned and tilted |
|---|---|
| ![render of a street](docs/img/render-street-1.png) | ![render of the same street, turned](docs/img/render-street-2.png) |

### Surfaces instead of squares, drawn on the graphics card

The first Render view drew every sample as a small square sized for the *original* camera position. Turned to the side, the ground and the walls broke into the picture's rows and columns (thin lines, gaps along the viewing direction). Now neighbouring samples are joined into two triangles each (colours and depth interpolated), except across a depth jump, so a surface stays a surface from any angle.

![left: the old loose squares, middle and right: the triangle surfaces from other angles](docs/img/render-squares-vs-mesh.png)

The triangles are drawn by the **graphics card** through WebGPU (no WebGL): each picture's grid is uploaded once (a vertex buffer and an index buffer), and a drawing is only the camera numbers and one draw call per kept picture, so turning and zooming no longer touch every pixel on the CPU. The same code exists as a software rasteriser on the CPU. With Compute on Auto the page times both on real drawings and uses the faster one (it tries the other again every 60 drawings; Settings, Development, Statistics shows both times); CPU only and WebGPU only are obeyed, and a failure of the chosen place is an error on the screen, never a switch.

![the same memory drawn by the card from an orbited view](docs/img/render-mesh-gpu.png)

What was measured (headless Chromium, the "card" is the software adapter SwiftShader, so no speed claim): the card's picture against the CPU rasteriser's on the same memory, three views, a 30 s walking video: 0.6-1.0 % of the lit pixels differ in whether they are lit, and the mean colour difference is 3.1-3.4 of 255 (limits set before: 4 % and 14). The CPU rasteriser took 22-28 ms for 257,000-353,000 triangles in the sandbox; the card's time on a real GPU is not measured yet (TESTS.md T29).

### What the cleaning network does so far

![left: the patch render with holes in grey; right: the same after the cleaning network](docs/img/cleaning-before-after.png)

The picture shows four held-out pairs (never trained on) after only 600 training steps on the CPU: left the render from the earlier pictures with its holes in grey (the walking people, who are kept out of the memory), right the same after the network. It fills the holes with a plausible dark or skin-toned shape; it does not make them people yet. Measured on 12 held-out pairs (the last pairs of a walking clip, with a gap to the trained ones; 77 training pairs, one clip, so a first signal and not a result):

| | raw render | after 600 steps | after 1,500 steps |
|---|---|---|---|
| colour error over the held-out crops (0 to 255, lower is better) | 23.8 | 21.5 | 19.1 |
| pixels where the render had no patch (7-8 % of pixels) | 81.1 | 47.9 | 25.1 |
| pixels where it had a patch | 19.3 | 19.4 | 18.5 (no change) |
| cleaned against another picture's truth (should be worse) | | 29.2 | 29.1 |

The limit set before the run (at most 0.90 of the raw error, i.e. 21.4) is missed narrowly at 600 steps (21.5) and met at 1,500 (19.1).

**Longer training with the triangle surfaces and far pairs (12 Dec 2026, 3,500 CPU steps, 212 pairs from three synthetic clips and one real street video; 160 for training, 40 held out; the model file is `web/trained/fsd-cleaning-network.fsdclean`, 132 KB, load it with "Load model file"):**

| held-out colour error (0..255) | raw render | cleaned (300 steps) | cleaned (3,500 steps) |
|---|---|---|---|
| near pairs (the camera has moved a little) | 24.3 | 16.2 | **13.7** |
| far pairs (two old pictures, a larger move) | 31.0 | 22.6 | **18.7** |
| pixels with no patch (28-30 % of pixels), near / far | 45.6 / 52.2 | 15.5 / 23.5 | 6.1 / 12.8 |
| pixels with a patch, near / far | 16.1 / 21.9 | 16.1 / 21.9 | 16.7 / 21.2 (no gain) |

Limits set before (cleaned <= 0.90 x raw, and clearly worse against another picture's truth): both met. The gain is all in the holes; the curve is flat from about 2,500 steps (13.2-13.7 for the last 1,000), so with this much data more steps do not help, more pairs from more places would. **It does not straighten lines or sharpen walls**: where a patch exists the net leaves it alone (16.1 to 16.7).

So it learned to fill holes with plausible colour and leaves the pixels that already have a patch alone. It does not yet straighten streaks or tilted walls. The numbers are small-data numbers: the plan is about 1,000 pairs from several videos.

## The workflow, from picture to render

1. **Picture.** A camera frame (or a frame of a video file) is read at full size for colours and at a small size for the networks.
2. **Two networks.** Depth (metres per pixel) and segmentation (road, sidewalk, building, person, vegetation, sky, ...).
3. **Pose.** The tracker follows image corners between pictures (a little more than 20 per second wanted) and the phone's gravity direction keeps pitch and roll steady; the camera height (a setting) gives the metric scale.
4. **Patches.** Every pixel of the depth picture becomes a small coloured square at its place in the world, taking its colour from the full-size picture. Sky, samples beyond 60 m and samples at depth jumps are dropped. People, riders and bicycles are kept apart: only the newest picture draws them, so there are no trails.
5. **Memory.** The last eight pictures' patches stay in the world. The newest picture wins where they overlap; older ones fill what the newest cannot see (what a passer-by hid, what was behind the camera).
6. **Render.** A software depth buffer draws the patches from the orbit camera.
7. **Training pairs.** When the camera has moved, the *earlier* pictures' patches are drawn from the camera's *new* place and compared with the picture the camera really took there. That is a free training pair (left: patches, right: the real picture), no labels needed.
8. **Cleaning network** (Development, Cleaning network). A small network of dilated convolutions learns to turn the left picture into the right one: it fills the holes and straightens streaks. Training runs on the graphics card (WebGPU) or the CPU, over several videos, and saves itself to a file every N steps so a night of training survives a crash and can go on the next day.

### How the gaps are filled

There are two kinds of gap and they are handled by two different things.

1. **Hidden in the newest picture, seen earlier.** A person walks past a tram: for a moment the tram behind them is not in the picture. The memory still holds the patches of the last eight pictures, and every one of them sits at its own place in the world. Where the newest picture has nothing (or something nearer), the older pictures' patches show through. The newest picture wins only where it actually has a patch (within half a metre); older pictures are drawn slightly darker the older they are. Nothing is blended and no network is involved.
2. **Never seen by any picture** (behind a parked car, the side of a house the camera never faced, the edge of the picture). The render leaves these empty, because inventing them is a guess. The cleaning network is the guess: it looks at the colours around the hole (its eyes reach 47 pixels, because its convolutions skip pixels in growing steps), at the hole mask and at the depth, and predicts a correction for every pixel. It was trained on pairs where the true picture is known, so it learns what typically fills a hole of that kind. It stays close to the render where patches exist (it only adds a correction) and works mostly where there is nothing.

### How moving things are kept clean (no ghosts)

Everything that can move is kept out of the memory:
- Pixels the segmentation calls person, rider, motorcycle or bicycle (plus a margin of two samples around them, because the segmentation edge is never exact) become **moving patches**. They belong to the newest picture only: they are drawn from it and then dropped. They are never added to the older pictures' patches, so they leave no trail behind them.
- They do not cover older pictures either, so the street or the tram behind a person is still there from the earlier pictures.
- Samples at a depth jump (the edge between a person and the wall behind) are dropped, so no thin streak connects the two.
- Training pairs are made from the static patches only. A person who stood in the picture is therefore a hole in the render and a person in the true picture, and the network learns what usually stands there (in the first test it paints the walking woman as a dark figure).

Limits, said plainly: cars, buses and trucks are treated as static, so a car that drives off can leave a ghost until its patches age out (eight pictures), and a person the segmentation misses leaves a short trail. The tracker's drift and the depth network's errors blur walls and double thin things such as poles; the cleaning network does not repair that yet.

Pairs are 128 pixels wide. Training uses random 64 by 64 crops, mirrored at random. One pair in five (in blocks of 20, with a gap) is never trained on and is what the report scores, against the raw render and against another picture's truth.

## What the app does

One picture fills the screen; the speed from the GPS is at the top left, the menu at the top right.
The view selector at the bottom left shows the active view; a tap goes to the next one, a long press lists them all.

| View | Shows |
|---|---|
| Input | the camera picture or a video file |
| Depth | metric depth from one picture, coloured near to far |
| Segmentation | road, sidewalk, people, vehicles, vegetation and so on (19 street classes) |
| Map | OpenStreetMap around the device; one finger pans, two fingers zoom |
| Render | the scene built from the last pictures as photo patches, seen from an orbit camera (one finger turns and tilts, two fingers zoom and turn, double tap resets) |
| Quiet | a dark clock with controls for a YouTube playlist, for when the screen should rest |

The menu holds the settings:

- **Model**: run on CPU or WebGPU; CPU threads (all cores or half); depth size (196 px, 266 px, 518 px, 518 px Base; the app starts with the smallest and offers a bigger one when its speed test says this device runs it near real time); depth scene (outdoors or indoors, downloads only that network); segmentation size (Phone or Standard); which networks run follows the view on the screen.
- **Input**: camera or a video file from the phone.
- **Display**: speed on or off, km/h or mph; full screen.
- **Motion** (experimental): estimates how the camera turns and moves from consecutive pictures.
- **Development** (a switch, off by default): when on, the status line shows timings and counters, and the pane lists raw messages, statistics (timings, memory, GPS, device) with Copy buttons, the experimental Motion setting, the training pairs and the cleaning network (choose a save file, start and stop training, load a model, how often it saves), and the small ground model's training controls.
- **About**: build id, WebGPU and the project.

There are no URL parameters; every setting is a button. Nothing is uploaded. The only outside requests are the map tiles
(OpenStreetMap), the playlist (YouTube, Quiet view only) and the one-time download of the network weights from the same site.

## How it works

Everything except the HTML is Rust compiled to WebAssembly. The page is static markup (Bootstrap 5 styles and icons, no Bootstrap
script) plus a single line that loads the Rust module.

**Networks.** Both run on an own small engine (`crates/nn`) that reads the ONNX files directly, so the same code runs on the CPU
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
./tools/build_perception.sh      # builds the wasm packages and puts the network files into web/pkg-perception (not committed)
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
