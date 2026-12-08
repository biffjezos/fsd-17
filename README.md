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
   fused into one surfel map. Depth is merged along pixel rays; a point on the same ray as an existing one, with a similar colour but a different depth (up to 35 %), joins it, and the better-observed one wins (`?layer=`, 0 = off), so a wall is one layer;
4. **flatten** (`src/flatten.rs`): points on one wall / floor / ceiling that have slightly different depths are moved
   onto one plane (Manhattan axes plus other big planes, offsets clustered within 20 cm, `?flatten=` metres, 0 = off). Only
   clusters that look like a wall / floor / ceiling are flattened: large (≥ 0.5 m²), thin (spread of repeatedly seen points ≤ 3.5 cm,
   or ≤ 5–10 cm when plain-coloured and large). Anything with relief and pattern (bed, blanket, furniture) keeps its detail.

**Start camera** (live). The phone's gyro gives the rotation, the position is fixed, so the scene fills in as
you turn on the spot. Depth runs about every 0.3 s. It does not track walking.

## Views (☰ → Show)
`planes` (default: every flat surface is one textured rectangle, points that are on no plane stay points) · `both` points + textured keyframe meshes · `mesh` · `points` · `splats` (flat surfaces found by RANSAC become flat cells of 5 cm, holes inside a wall are closed, so a ceiling is one plane) · `room` (walls, floor, ceiling as
rectangles snapped to the room's axes, `src/layout.rs`).
Drag = orbit, pinch = zoom, two-finger drag = move, ◎/▣ = centre on the camera or the whole scene.

## Menu
Load footage · Cam (chase/top/orbit) · Show · Env (indoor/outdoor depth model) · Fov (long-side field of
view of the camera, default 67°) · Orient · Points −/+ · Clear · Save / Load / Reset model.
The stats line shows the **build id** (commit) so you can tell which version you are looking at.

## Layout
| File | Role |
|---|---|
| `src/sfm/` | `orb.rs` features + matching · `geom.rs` Sim3/rotation maths · `ba.rs` bundle adjustment · `mod.rs` pipeline |
| `src/map.rs` | surfel map (SoA `pos`, `col` shared zero-copy with JS), multi-level voxels, pruning |
| `src/splat.rs`, `src/layout.rs` | normals, plane finding, planar splats · Manhattan room rectangles |
| `src/flatten.rs` | snap points of one surface onto one plane |
| `src/mesh.rs`, `src/math.rs` | depth map → textured mesh · projection helpers |
| `src/lib.rs` | wasm-bindgen API: `Engine`, `Reconstruction`, `build_mesh` |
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

## URL parameters (all optional)
`show`, `env`, `fov`, `orient` · `frames` (keyframes, 90) · `featWidth` (feature image width, 640) · `stride` (depth
sampling, 3) · `interval` (live seconds between depth frames) · `max_age`, `max_radius`, `max_depth`, `max_surfels`,
`base_voxel`, `levels`, `edge_thresh`, `carve_margin`, `weight_cap` (surfel map) · `metricModel` (own ONNX URL) ·
`threads=1` (cross-origin isolation for multi-threaded CPU).

## Models
Metric Depth Anything V2 Small (indoor / outdoor), re-exported at fixed input sizes
(`web/models`, `tools/export_metric_onnx.py`, `tools/postprocess_onnx.py`; 49 MB each, fp16 weights).

## Hosting
Push to `main`; `.github/workflows/pages.yml` deploys `web/`. One-time: repo Settings → Pages → Source: GitHub Actions.

## Limits
Monocular depth is noisy at edges and its scale drifts between frames (the bundle adjustment estimates one scale
per frame). Fast, blurry or low-overlap stretches of a video cannot be connected and are left out.
Walking in the live mode is not tracked. iPhone is out of scope. MIT licence.
