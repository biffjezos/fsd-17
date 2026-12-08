# CLAUDE.md — handoff notes for birdseye

This project started in a claude.ai chat with Biff (the repo owner) and moved here.
Read README.md first for the architecture. This file has the context the README doesn't.

## Goal (from Biff)
A very simple app: phone camera feed → live 3D **bird's-eye / drone shot** that keeps
expanding as you walk, turn and go straight. It should auto-discard data that is too far,
too old or obstructed. Rust + WASM embedded in an HTML page. The inspiration is Tesla FSD v15
"Reality View" (Nov 2026: a generative overhead visualization). The long-term aim is a
**very realistic textured** reconstruction. The coloured point cloud is only the starter,
and the design must allow evolving towards that (see the README roadmap: oriented surfels → soft
blending → online 3D Gaussian Splatting → or TSDF mesh).

## Decisions Biff made
- Target device: **Android Chrome** (no WebXR any more: camera + gyro, or loaded footage). iPhone is out of scope.
- Depth: pretrained metric Depth Anything V2 Small (ONNX via onnxruntime-web), poses from our own SfM.
  aligned to metric with ARCore depth samples / hit-test.
- Delivery: Rust source + build. Hosted on GitHub.
- He prefers being asked clarifying questions before big/detailed work.

## RULE: no URL parameters, ever (Biff, Dec 2026)
Every setting is a default or a button in the ☰ menu (stored in localStorage): Source, Show, Texture, Refine, Env, Depth detail (140/196/266),
Compute (auto speed test | GPU | CPU), Fov (auto | fixed), Orient. Defaults are the best known values. `params.get(name)` in `web/main.js` no longer
reads the URL; it reads an optional *developer* override from localStorage key `p:<name>`. Every `?name=` mentioned in the notes below is only that
developer override now, never a URL flag. Do not add new flags: add a menu button or pick the best default.

## Layout
See README.md ("Layout"). Short version: `src/sfm/` solves camera poses of a whole video (ORB features,
matching, Sim3 RANSAC, global bundle adjustment with depth priors); `src/map.rs` fuses depth into surfels;
`src/splat.rs` + `src/layout.rs` make flat splats and room rectangles; `web/main.js` wires camera/footage/UI.

## State (Dec 2026)
- Footage → SfM → fused scene works end to end on the owner's real video (about 66/90 keyframes connect; fast
  blurry stretches do not and are reported in the status line). Nothing is verified on a real phone yet.
- Live camera = gyro rotation + fixed position + metric depth. Tracker, ICP, pose graph, epipolar tracking,
  AR/WebXR, relative-depth model, fusion/smooth/stitch/overlap options were all removed as not working.
- Tried and rejected: a per-frame depth offset in the bundle adjustment (cost only 4 % lower, renders slightly worse).
- Done since: depth merged along rays, flatten step, splat view default with hole filling. Mesh view still shows per-frame
  slabs (it is built from raw per-frame depth, not from the flattened map).
- Flatten only touches wall-like clusters (large, thin, plain colour); a patterned blanket test guards this. Literature basis:
  planar priors apply only to planar/low-texture regions (ManhattanSDF, PlanarGS use semantics for that; we use size, thickness
  and colour as a proxy), COLMAP fuses only depth that is consistent across views (we merge same-ray layers instead).
- Semantic segmentation (SegFormer-B0 ADE20K, int8, `web/models/segformer_b0_ade_q.onnx`, `web/seg.js`) labels every keyframe; per-surfel class by majority vote; `flatten` flattens clusters that are mostly wall/floor/ceiling/window/door/painting and never bed/curtain/furniture, geometry gate is the fallback (`?seg=0` disables). Footage and live camera share `perceive`, `integrateFrame`, `flattenMap` in `web/main.js` (live flattens every 6 frames, gravity from the gyro).
- Live camera = growing footage: capture only queues sharp frames as JPEGs (`liveCapture`); `liveWorker` processes the queue at the device speed (depth, segmentation) and feeds the same `Reconstruction`; every 8 keyframes `solveAndFuse` re-solves all of them and rebuilds the scene (gyro preview until the first solve places >= 4 frames); Stop camera drains the queue, then runs one final solve from scratch (`finishLive`); the feed is also recorded (MediaRecorder) and can be saved with "Save camera video". Footage uses the same `solveAndFuse`.
- SfM drops match sets that still disagree after the first refinement and solves again (up to 3 rounds); people/animals (ADE 12, 126) get depth 0 so they are ignored; a final live solve that places <80 % of the frames of the last live solve is discarded and the live scene kept. UI: Source toggle (camera | file) + one Start/Stop button.
- Gravity for flatten: with phone sensors it is derived per keyframe from the gyro pose (`gravityUp`), not from the camera up average (tilting the phone toward the floor made a tilted second floor). Floor/ceiling-labelled sheets that are not level (>20°) are not accepted as surfaces; labelled floor/ceiling/wall points are pulled onto a level/vertical surface from further away (5×/2.5× reach). Removed: quality weighting, forgot/stat exports, relative-depth model leftovers. The info text collapses (tap it).
- Two passes in `fuseScene`: pass 1 fuse+flatten finds the surfaces, pass 2 moves each view's wall/floor/ceiling-labelled depth along its camera ray onto them (`refine_depth`, the per-view depth tilts a floor differently, giving stacked tilted floors) and fuses again (`?passes=1` disables). `alignToGravity` rotates the solved world so gravity is +y (the SfM world is the first camera's frame; looking at the floor first tilted the whole scene).
- Plane textures: holes in a flat surface are guessed from the nearest seen texels (<=10 cells, relaxed towards the surrounding colours, `splat::fill_holes`); textures are rebuilt from the map each time so real data replaces guesses. Footage solves and shows the scene after 5 frames, then every 8 (same as live); the second pass keeps the last finished scene on screen (`state.hold`). The gyro is only used for gravity (`gravityUp`) and the camera marker before the first solve; the gyro-placed preview was removed.
- Ceiling only after a clear corner (>=2 perpendicular walls, `flatten::corners_clear`): before that no ceiling plane is flattened or textured (it stays loose points). After pass 1 the world is rotated so the level surfaces found are exactly horizontal (`level_up`, `refined_up`) and pass 1 is redone once if it was off by >1°.
- Real pixels: after every fuse `textureViews` hands up to 36 real frames (640 px, scene-scaled depth, pose) to the engine; `splat::texture_from_views` repaints each plane texture at ~1.5 cm/texel from the frames that see the spot squarely and not occluded (frame depth must match the plane), coarse fused texture as fallback (`?realtex=0` disables, `?texViews=N`).
- View modes: Show = planes | splats | mesh | points | room (the old "both" is gone), plus a Texture on/off toggle (off = one neutral colour shaded by surface angle; `renderer.flat`, `u_flat` in the shaders). The mesh view is the raw per-frame depth of the solved frames, built when the view is opened (`buildMeshView`); it is not built from the flattened map.
- Open: focal-length refinement in BA, connecting blurry segments, Manhattan snap of the SfM result,
  windows/doors, texture refinement. See docs/PIPELINE.md.

## Build quirks
- `rustc 1.97`; CI clippy is newer (`-D warnings`). `wasm-opt` disabled in Cargo.toml metadata.
- Rebuild: `cargo build --release --target wasm32-unknown-unknown` then
  `wasm-bindgen target/wasm32-unknown-unknown/release/birdseye.wasm --target web --out-dir web/pkg --no-typescript`
  (`web/pkg` is committed so the site works without a build step).
- Labelled non-structural surfels (bed, curtain, shelf, furniture; any class not in `structural_class`) never join plane cells (`planar_splats` takes `cls`) and their pixels are not painted onto planes (`View.labels`, `add_view` takes labels), so curtains/beds keep their depth and no extra boards grow from hole filling.
- Planes are always full rectangles (`plane_textures` fills the whole bounding box, guesses replaced by real data as it grows). Passes default to up to 6 and stop early when the flattened point count changes <1 % between passes ("settled"); every new solve re-fuses, so refinement resumes with new frames. Not done: merging old/far data to cap memory on very long sessions.
- Room view removed (JS tracks, renderer quads, `Engine.room`, `layout::room_layout`); `layout.rs` only keeps `manhattan_axes` for flatten. Show = planes | splats | mesh | points.
- Backend speed test (`depth-worker.js` `ep:'auto'`, `depth.js`): with a WebGPU adapter the first load times the depth model on WebGPU and on CPU (wasm) on a dummy image, keeps the faster one and stores it in localStorage (`birdseye-ep:*`, per model size/cores); later loads use the stored choice (`?ep=auto|webgpu|wasm` forces/retests). Segmentation always uses wasm. No WebNN (not in Android Chrome).
- App cache: `coi-sw.js` is registered always and caches app files (network first, offline fallback) and the onnxruntime files from jsDelivr (cache first); `?threads=1` registers it as `coi-sw.js?coi` which also adds the isolation headers. Models stay in the page's own Cache API.
- Memory cap: pictures kept for ≤120 frames spread over the walk (`trimMemory`, `?maxKeep`), ≤90 frames fused per scene (`?maxFuse`), live queue stops at 240 frames. Idle refinement (`idleTick` interval): when nothing is processing, the finished scene is refused with step 2 / 64 texture views, then step 1 / 100 views; a new solve restarts it (`?idle=0` disables).
- "Refine" button (`btnRefine`, stored as `refine`, `?idle=0` still disables): on / running… / done / off; status line says which idle level runs.
- Grid-aligned planes: `splat::snap_planes` (called in `Engine.splats`/`plane_textures`) makes floor/ceiling normals exactly ±up and walls exactly vertical and square to each other (yaw = circular mean of wall directions mod 90°), refits d, and sets `Plane.u/v` so the texture's u edge lies flat on the world grid. Missing texels stay transparent (alpha) beyond `FILL_REACH` (the "whole bounding box" fill was reverted). Desktop: right/middle button drag or shift/ctrl/cmd + drag pans the world (`DroneCam.attach`).
- Hidden points: `Engine.cull_hidden` (end of `flatten`) removes points behind a flattened wall/floor/ceiling when all cameras (`Engine.cams`, recorded per fused frame) are on one side, within the surface's extent; surfaces with window/door labels (>8 % of inliers) are skipped. Not done: keeping new points only after confirmation by later frames (map-level carving exists but `prune` is off in `fuseScene`).
- Memory budget (`MEM_MB` in main.js: 30 % of `navigator.deviceMemory`, ≤50 % of the JS heap limit, `?mem=MB` overrides) drives `MAX_KEEP`, `MAX_TEX`, `MAX_QUEUE`; `memPressure()` (wasm memory + JS heap) halves the kept pictures, stops live capture and pauses idle refinement. On ≤2 GB devices the 60 MB+ model skips the WebGPU/CPU race (CPU).
- Camera marker is as wide/high as the picture (`state.camAspect`, `setLines(cam, trail, aspect)`): landscape footage → wider than high.
- Plane/splat views take their planes from the flatten result (`Engine.scene_planes` = the exact grid-aligned surfaces the points are snapped onto, RANSAC only before the first flatten), so walls in planes view match the points view; unseen parts of each rectangle are alpha. `Engine.clear` also clears the planes.
- docs/PLAN.md = the agreed plan (structure → object boxes → support → real pixels → one renderer → detail). `Show: boxes` (`boxes.rs`, `Engine.box_textures`) is the untextured-ish stage-1 prototype; it is not yet the unified pipeline.
- Boxes: faces are painted by every frame that sees them unobstructed (no depth match; wall/floor/ceiling-labelled pixels are skipped as background), `boxes::settle` lowers a box onto the floor or the box below (≤1.2 m). Idle refinement now has 4 levels (frames, texture views, depth stride 3→2→1) and keeps going while the memory budget allows.
- Frame selection (`web/frames.js`): footage is scanned densely (every ≥0.1 s, 160 px copies), each moment gets a blur index (edge energy lost under extra blur; content-independent) and an exposure-normalised thumbnail; keyframes are chosen by change (parallax proxy) with the sharpest frame of each stretch, threshold grows until ≤ `?frames` (90). Live capture uses the same blur index, the thumbnail change and the gyro turn rate. The old fixed 0.3 s slots and Laplacian variance are gone. NOTE: the hotel clip is a clean 3D render without blur, so its lost frames (12/29 placed) come from the SfM, not from frame selection.
- Gravity from walls when no floor/ceiling is seen (`flatten::level_up` fallback): one wall removes the tilt along its normal, two walls fix it fully — fixes the 'tower of Pisa' wall of a laptop camera (no gyro) that is not square to the wall; applied by the retilt step in `fuseScene` (point level, before planes/boxes).
- REGRESSION FIX (Dec 2026): the change-based frame selection is opt-in (`?select=change`; default is the old 0.3 s slots, best of 3 by Laplacian variance, which connects 12/29 on the hotel clip vs 4/18 for the first change-based version). Hidden-point culling is opt-in (`?cull=1`). `scene_planes` = flatten planes + RANSAC planes that are not duplicates (restores floor etc.). Planes only refuse to paint things that keep their own depth (`splat::keeps_own_depth`: bed, sofa, chairs, table, curtains), so TV/shelf/painting on a wall are painted onto it. LESSON: check each change on the hotel clip (planes view + frames placed) before pushing to main.
- FOV is estimated (`Reconstruction.estimate_fov`, called at the start of `solveAndFuse` while `state.fovAuto`): candidates 50-105° on the first solve, ±10 % afterwards, scored by frames placed (×10) minus mean reprojection error. The hotel clip dropped 17/29 frames at the assumed 67° and places 29/29 at 85°: the dropped frames were a wrong-FOV problem, not frame selection. The Fov button or `?fov=` turns the estimate off. Hidden-point culling is on by default again (`?cull=0` disables); it removed nothing on the hotel clip.
- FOV search is staged (coarse 50-105°, then ±6 %, ±3 % on later solves). Hotel clip: 92.1°, 29/29 placed; owner's recorded clip: 72.7°, 14/30 placed.
- Keyframes by shared features (Dec 2026): `Scanner` (Rust, ORB 800 pts) + `web/frames.js` `pickKeyframes`: footage is scanned densely (dt = max(0.1 s, dur/400), 480 px copy) and a frame becomes a keyframe when it shares < `OVERLAP` (0.5) of its features with the last one (ORB-SLAM rule); live capture does the same every 0.4 s. No blur/Laplacian/0.3 s slots any more. Verified: hotel clip 16/16 placed at 95° (auto FOV); owner's clip 17/59 placed at 84.5° (old selection: 14/30) — the owner's clip is still only about 30 % connected; cause not found yet (fast pans, low overlap).
- Memory (replaces the older notes about `MEM_MB`/`memPressure`): `BUDGET_MB` = 55 % of `navigator.deviceMemory` (≤ 3000, ≥ 700; dev override `p:mem`). `usedJSHeapSize` ignores typed arrays, so `appMemoryMB()` adds up baseline 250 + models (depth mb×2.5 + 60 seg) + wasm memory + bytes of all kept frames (`bytesOf`) + queue. `trimMemory` drops pictures (every 2nd/4th/... frame) until they fit `frameBudgetMB()` (budget − base − models − 33 % reserve for wasm growth); `MAX_TEX()` and `MAX_QUEUE` follow from it; `window.birdseye.mem()` shows the numbers. Hotel clip accounts ~490 MB with a 1126 MB (2 GB device) budget.
