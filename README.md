# birdseye

Turn a video (or the live phone camera) into a **textured 3D room you can fly around**, seen from above like a
drone shot. A small, honest cousin of Tesla's "Reality View": it reconstructs what the camera actually saw.

Static site, no server: **Rust → WASM** (structure from motion, surfel map, plane/room fitting) + **WebGL2**
(renderer) + **Depth Anything V2 Small metric** (ONNX, onnxruntime-web, WebGPU → CPU fallback).
Target: Android Chrome. Hosted on GitHub Pages (`web/`, built WASM committed in `web/pkg`).

## Two ways to use it

**Load footage** (☰ → Load footage, the good one). Offline, no hurry:
1. up to 90 keyframes are taken from the video; each gets a metric depth map;
2. `src/sfm` solves **all camera poses together**: ORB-style features, brute-force Hamming matching,
   pair candidates from a sliding window plus loop candidates (bag-of-words similarity), RANSAC similarity
   fits on depth-lifted points (rotation-only fallback), spanning tree for start poses, then a global
   **bundle adjustment** per frame (rotation, position and depth scale) with reprojection and log-depth
   residuals. Frames that fit badly are dropped and named in the status line;
3. of every three placed frames the best-fitting one is kept; its depth map is scaled, placed at its solved pose and
   fused into one surfel map. Depth is merged along pixel rays; a point on the same ray as an existing one, with a similar colour but a different depth (up to 35 %), joins it, and the better-observed one wins (developer override `p:layer`, 0 = off), so a wall is one layer;
4. **flatten** (`src/flatten.rs`): points on one wall / floor / ceiling that have slightly different depths are moved
   onto one plane (Manhattan axes plus other big planes, offsets clustered within 20 cm, developer override `p:flatten` in metres, 0 = off). Only
   clusters that look like a wall / floor / ceiling are flattened: large (≥ 0.5 m²), thin (spread of repeatedly seen points ≤ 3.5 cm,
   or ≤ 5–10 cm when plain-coloured and large). Anything with relief and pattern (bed, blanket, furniture) keeps its detail.

**Start camera** (live). Live is footage that is still growing: the capture only queues sharp frames, a worker gives each
one a depth map and a segmentation at the device's speed, and every 8 keyframes all of them are solved again (global poses +
fusion) and the scene is rebuilt; Stop drains the queue and runs one final solve from scratch. The gyro is used for gravity
(and for the camera marker before the first solve), the positions come from the same SfM as for footage, so walking is tracked
as far as the features connect. Old and far data expires (see *Limits*); the feed can be saved with "Save camera video".

## Views (☰ → Show)
`scene` (default: every flat wall / floor / ceiling is one grid-aligned textured rectangle, repainted from the real frames, plus
textured boxes for objects; no loose points) · `splats` (flat cells of 5 cm, holes closed) · `points` (the raw coloured surfels).
Texture on/off, Cam chase / top / orbit. Drag = orbit, pinch = zoom, two-finger drag (desktop: right button or shift + drag) =
move, ◎/▣ = centre on the camera or the whole scene.

## Menu (all settings are buttons; there are no URL parameters)
Source (camera | file) + Start/Stop · Cam · Show · Texture · Objects (plain | SAM) · Refine · Env (indoor/outdoor depth model) ·
Depth detail (140 / 196 / 266) · Compute (auto speed test | GPU | CPU) · Fov (auto | fixed) · Orient · Points −/+ · Clear ·
Save camera video · Save / Load / Reset model. Every value is kept in localStorage; `params.get(name)` in `web/main.js` reads
only an optional developer override stored under `p:<name>` (never the URL). The stats line shows the build id (commit).

## Layout
| File | Role |
|---|---|
| `src/sfm/` | `orb.rs` features + matching · `geom.rs` Sim3/rotation maths · `ba.rs` bundle adjustment · `mod.rs` pipeline |
| `src/map.rs` | surfel map (SoA `pos`, `col` shared zero-copy with JS), multi-level voxels, pruning |
| `src/splat.rs`, `src/layout.rs` | normals, plane finding, planar splats, plane textures from real frames · Manhattan axes |
| `src/flatten.rs` | snap points of one surface onto one plane |
| `src/boxes.rs`, `src/math.rs` | object boxes from labelled voxels · projection helpers |
| `src/lib.rs` | wasm-bindgen API: `Engine`, `Reconstruction`, `Scanner` |
| `web/main.js` | app wiring: camera / footage / UI · `depth.js` + `depth-worker.js` depth model · `renderer.js` |
| `docs/PIPELINE.md` | what the steps are and what is still open |

## Build and test
```bash
cargo test --release
cargo clippy --release --all-targets -- -D warnings
cargo build --release --target wasm32-unknown-unknown
wasm-bindgen target/wasm32-unknown-unknown/release/birdseye.wasm --target web --out-dir web/pkg --no-typescript
cd web && python3 -m http.server 8000
```
Real-video dev harness: `SFM_DUMP=dir cargo test --release real_dump -- --ignored --nocapture`.

## Developer harness
`node tools/render_footage.mjs <video.mp4> <outDir> [--ort <onnxruntime-web dist>] [--set detail=266] [--dump <dir>]` drives the real app headlessly (depth,
segmentation, SfM, fusion), writes screenshots of every view plus `stats.json`, and exits non-zero when fewer than
`--min-placed` frames get a pose. `--dump` writes the keyframes for `SFM_DUMP=<dir> cargo test --release real_dump -- --ignored --nocapture`
(`SWEEP=1` placed frames per FOV, `COMPONENTS=1 FOV=90` connected components). Use it on a real clip before pushing changes to the pipeline.

## Models
Metric Depth Anything V2 Small (indoor / outdoor), re-exported at fixed input sizes
(`web/models`, `tools/export_metric_onnx.py`, `tools/postprocess_onnx.py`; 49 MB each, fp16 weights); SegFormer-B0 ADE20K
(int8) for wall / floor / object labels; optional MobileSAM for object outlines.

## Hosting
Push to `main`; `.github/workflows/pages.yml` deploys `web/`. One-time: repo Settings → Pages → Source: GitHub Actions.

## Limits
Monocular depth is noisy at edges and its scale drifts between frames (the bundle adjustment estimates one scale
per frame). Fast, blurry, low-overlap or plain-wall stretches of a video cannot be connected and are left out (the solve log says
why). Live mode keeps a bounded window: surfels not seen for a while or far from the camera expire, and the number of
kept pictures follows the device's memory. iPhone is out of scope. MIT licence.
