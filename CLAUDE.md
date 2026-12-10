# CLAUDE.md: handoff notes for Full Space Drama 17 (FSD 17)

Read README.md first. This file has the context the README does not.

## What Biff wants (9 Dec 2026)
- "The same as Tesla's FSD v15 Reality View, scaled down": a phone camera on a **bike** (also walking) → live top-down 3D view.
  The phone may also be **panned**. Android Chrome. iPhone is out of scope.
- **Rust for everything except the HTML UI** (no other JavaScript). GPU through WebGPU from Rust; CPU when that is faster.
  The same code must get faster when a GPU is added to his (8-core) machine. Real time is good, near real time is fine,
  several seconds per frame is acceptable.
- **No URL parameters, ever.** Every setting is a default or a button in the UI.
- He prefers to be asked clarifying questions before big work, but is impatient with questions that restate the obvious.
- He deleted the old code on purpose ("restart from scratch"). It is in git under the tag `legacy-v1`.

## Why the restart (measured, do not repeat the mistakes)
The legacy app fused monocular depth (Depth Anything V2 metric) into a photogrammetric scene and tuned many stages by eye.
On a 4 s ScanNet clip I measured: poses were fine (SIFT + incremental SfM + BA: 0.6 px; the old solver was only modestly worse);
focal length cannot be recovered from reprojection error on such a clip (flat from 40° to 75°); the network's depth is about
8-9 % off (about 20 cm at 2.6 m), and per-frame scale+shift alignment, a higher-resolution model and a plane-sweep refinement
barely moved that. A "plane thickness" number I used first was contaminated by real scene structure and is not a valid metric.
**Lesson: define the metric and the held-out test before changing code; do not declare a stage good by looking at pictures.**
Scripts of that analysis were in a scratch folder and are not kept; the conclusions are above.

## What Reality View is (secondary coverage only, not Tesla documentation)
A roughly 1B-parameter diffusion model, about 36 FPS, conditioned on the car's shared vision features, redrawing the scene from
a virtual overhead camera. It is not a reconstruction. Earlier Tesla visualisations came from a top-down occupancy grid.
So the target here is a coherent top-down scene (road, walls, objects), not photogrammetric texture.

## Plan (5 steps)
1. **Recorder (done, see below)**: video + IMU + GPS + per-frame timestamps on one clock, plus a replay mode (not built yet).
2. **Perception in Rust (burn)**: depth (outdoor metric model for rides) and segmentation, CPU and WebGPU backends chosen at run time.
   Spike result: `spikes/burn-depth` (works, matches onnxruntime; read its README for the fp16 and speed caveats).
3. **Ego-motion**: gyro rotation + translation from scale cues (ground plane and mount height, metric depth, GPS speed if present,
   visual focus of expansion when not rotating). Estimate the camera-IMU time offset online. Down-weight fast pans (blur).
4. **Memory**: rolling ego-centric top-down semantic + height grid with decay (this is also the "discard too old / too far" rule);
   moving objects tracked separately, never baked into the static grid. A prototype on an indoor clip gave a coherent L-shaped corner
   (93 % of accurate SfM points inside an occupied cell); one clip, no gyro, lenient check.
5. **Renderer**: plain wgpu top-down render first; a learned overhead renderer (the Reality View analogue) only after that, and it needs
   training data and a GPU that the sandbox does not have. What it would train against is an open research question.

## Recorder: what is verified and what is not
Verified in headless Chromium with a fake camera (`tools/test_recorder.mjs` + `tools/check_recording.py`, 12 s run): all 754 injected
IMU events logged with identical values and timestamps, all orientation events, GPS fixes, marks, frame log = video frame count
(377 = 377), mp4/H.264 decodes, capture times present.
**Not verified (needs a real phone and a real ride)**: real sensor delivery rates and jitter, GPS speed availability and rate,
`captureTime` behaviour of a real camera (here it was slightly after the callback for some frames, min -11 ms), frame drops under
load, battery and heat, wake lock, long recordings.
Known gaps:
- Video chunks are held in memory until Stop; a crashed or killed tab loses the ride. Fix: write to OPFS incrementally.
- mp4 chunks arrive in ~3.4 s fragments in headless Chromium (software encoder), so the status line's MB counter lags; webm streams per second.
- The first GPS fix can carry a timestamp before the recording started (seen in emulation); replay must drop fixes older than `start_t`.
- Frame↔video alignment relies on the frame log order and a constant offset (MediaRecorder gives no per-frame timestamps); the camera-IMU offset
  is to be estimated online anyway.
- Test-environment artefacts, not bugs: emulated GPS alternates with `error 2` after each `setGeolocation` (also in a page with no recorder code);
  headless has no wake-lock permission; Chrome sends one all-null `devicemotion`/`deviceorientation` event when no sensor exists (the recorder
  logs it and does not count it as data, so the status line warns).

## First real-phone recordings (9 Dec 2026, Biff's Android 10, Chrome 158, back camera 720x1280)
Read from the on-page report he pasted (old report format):
- IMU about 60 Hz (gap median 16.7 ms, p95 17.7), orientation about 58 Hz per stream (absolute and relative both arrive, so the combined rate is about 116/s), delivery latency 0.1 ms,
  `captureTime` present on every frame (callback minus capture about 5-6 ms), `receiveTime` absent. Frames ran at 25-30 fps with 66 ms gaps (15 fps) now and then.
- Recording 1 (23 s, indoors): one 2.7 s stall of both IMU and orientation while the camera kept going (cause unknown; the new report prints stall times and the recorder now logs page hidden/visible).
  GPS: no fix in 23 s (timeout, indoors), so GPS speed availability is still unknown.
- Recording 2 (6 s, deliberate tilting): "peak rotation rate 0.0" although 369 IMU samples arrived. The old report could not say whether the gyro values were null, exactly zero or the phone was still.
  The new report counts samples with numbers / exactly zero / all-null and prints how far each orientation stream turned. **Open: does devicemotion.rotationRate carry real values on this phone?** If not, rotation must come from the orientation stream.
- BUG found by that report and fixed: a second recording in the same page logged every frame twice (an old `requestVideoFrameCallback` loop survived Stop and woke up in the next recording). `tools/test_recorder.mjs` now records twice; the old code gives log 514 vs video 256, the fix 255 vs 255.

- Recording 3 (24 s, build b355fc7, deliberate tilting and two marks): **`rotationRate` is null in all 1427 motion samples: the browser gets no gyroscope from Biff's phone** (Android 10, model hidden by the UA).
  Accelerometer fine (gravity length 7.2-13.6 m/s2 while moving), no stalls over 500 ms this time, camera 24.5 fps, GPS one network fix of 2000 m accuracy with null speed (indoors).
  Orientation arrives at about 117/s because both listeners fire and the plain `deviceorientation` carries `absolute=true` (the browser has no relative orientation without a gyro), so the two streams are
  compass + accelerometer data, noisy and disturbed by metal (a bike frame). Consequence for step 3 (ego-motion): do NOT plan on gyro rotation priors for this phone; rotation has to come from video (feature or
  depth based visual odometry) with the absolute orientation as a slow, noisy reference. `Sfm::gyro_edge` ideas from the legacy app do not apply here. Unknown: whether other phones he may use have a gyro
  (ask for the model, or compare with a second phone). Log field `src` (new) says which listener produced an orientation record.

- Recording 4 (31 s, outdoors, build 4234c82, model **25028RN03L** per Biff; I could not confirm its sensor list online): still no gyro (1864 null), accelerometer 60 Hz, no stalls.
  **GPS works outdoors: 19 fixes, accuracy median 2.2 m, speed given in 18 of 19 (median 0.36 m/s), but gaps up to 7.7 s between fixes (0.6 fixes/s).**
  **Camera delivered only 14.7 fps (median gap 66.7 ms) at 720x1280 outdoors, versus 24.5 fps indoors earlier**: cause unknown (CPU/encoder load on a budget phone? Chrome limiting?); the new Camera button (480p/720p/1080p) is for finding out.
  `deviceorientation` and `deviceorientationabsolute` delivered identical data (the plain one reports absolute=true), so the recorder now drops the duplicate (`abs_seen`).
  The report's earlier pan/roll numbers were Euler-angle artefacts (upright phone: alpha and gamma trade places, peaks of 962 deg/s); `segment` now uses the rotation matrix (camera bearing, elevation, horizon roll, geodesic rate).
  The UA string says "Android 10; K" for every Chrome (frozen User-Agent), so it says nothing about the real Android version or model.

- Camera size experiment (build a5833c7, same phone): the "480p" setting delivered 480x640 at 19.5 fps; the "720p" setting ALSO delivered 480x640 (19.9 fps) although the first outdoor run had given 720x1280;
  "1080p" failed with "Could not start video source". Frame gaps are multiples of 16.7 ms (vsync of the page), median 50 ms. So resolution is not what limits the frame rate on this phone; suspects are auto-exposure
  fps ranges or phone load. The recorder now falls back (chosen size -> 720p -> 480p -> no size) and logs every failed request; a "Frame rate: 30 required" button asks for min 30 fps; the report prints the camera's own
  capture-time gaps to separate "camera is slow" from "page is slow". `tools/test_camera_fallback.mjs` simulates a refused 1080p.
- Orientation from the compass stream is NOT validated: panning gave "pan 473 deg, up to 1570 deg/s" and a still-ish stretch gave hundreds of deg/s. Walking and hand motion with a magnetometer is noisy; no ground truth yet.
  Proper test to define before using it: phone on a table turned by a known angle (4 x 90 deg) and held still; compare measured bearing change and the jitter at rest.

- Landscape recording (build 5db1531, 1280x720, screen 90 deg, no rotation): the 720p request WAS honoured this time. The page saw 22.5 fps and the camera's own capture times give median gap 40.2 ms (24.9 fps), p95 70 ms,
  so the camera itself delivers about 25 fps with drops (the page is not the bottleneck). Across all runs the rate varied 14.7-25 fps by conditions, not by resolution. "30 required" was not tried yet.
  Compass orientation again showed implausible peaks (fastest rotation 874 deg/s over 0.2 s): treat it as unvalidated and spiky. Next risk to retire: can rotation be recovered from the VIDEO alone (no gyro), checked against
  the compass over the same segments and against a table test with known 90 deg turns.

## Replay page (9 Dec 2026, `web/replay.html`, `crates/recorder/src/replay.rs`, `crates/core/src/{vo,orient}.rs`)
Picks a video (+ optional ride log), seeks through it every 50/100/200 ms, cuts black bars, measures image motion on a 320 px copy (Shi-Tomasi corners in the upper 70 %, pyramidal Lucas-Kanade, RANSAC similarity: shift, roll, scale),
turns the centre shift into yaw/pitch with an ASSUMED field of view (button: 60-90 deg), and with a log compares video yaw steps with the compass bearing steps over a +-1.5 s lag search (Pearson r, slope, the field of view that would make them equal).
Verified: exact-motion unit tests (shift 3.4/-1.7 px within 0.15 px, roll 1.5 deg within 0.2 deg, scale 2 % within 0.6 %); in headless Chromium a known 79 deg pan measured +78 deg; positive control log (300 ms clock offset) gave lag +300 ms, r 0.95, slope 0.94;
negative control gave r 0.21 "DO NOT AGREE". `tools/make_pan_videos.py` + `tools/test_replay.mjs` reproduce these.
NOT verified: any real phone ride; the Grok clip (synthetic walk, 832x352 with 88 px black bars each side, 24 fps, 30 s) runs (299/299 steps, 63 % inliers, scale 1.003 per step = forward motion) but has no ground truth and generative video is not geometrically consistent, so it is a smoke test only.
Limits: forward walking/riding makes near objects move too (the similarity fit takes the dominant motion; far field preferred), blur and plain walls lower the inlier share, the video clock vs log clock is aligned only by the lag search.

### First Replay on a real phone video (9 Dec 2026, build 755f792, screenshot pasted by Biff, what he did while recording is unknown)
720x1280, 18.6 s, no black bars (720x1279), 161 of 185 frame pairs gave an estimate, median inlier share 23 % (low), yaw from video net -168 deg / path 1474 deg / fastest 352 deg/s, pitch net +215 deg,
roll median 1.75 deg per 100 ms step, scale median 1.0200 per step. Compass comparison over 160 steps: best lag +60 ms, r = 0.64, compass deg per video deg 0.34, "FOV that would make them equal" 27 deg (assumed 70): WEAK.
Reading: the two curves have the same shape and the clocks line up within 60 ms (so the camera-IMU offset is small), but the video yaw is about 3x larger than the compass yaw, and 27 deg is not a possible field of view for this camera,
so either the video number is inflated (translation and a rolled phone leaking into yaw, only 23 % inliers, 17 deg/s of steady roll looks too large) or the compass is compressed. NOT decidable from this recording: no ground truth.
Decided tests (TESTS.md): T1 now also runs the table turn through Replay (truth 360 deg), new T2b is a straight walk with the phone held fixed (truth about 0 deg, measures the leak). Do not use video yaw magnitude in step 3 before those two.

### Replay rotation fix with a rendered oracle (9 Dec 2026, after the first real video)
`tools/make_walk_videos.py` renders a walk through a textured street (ground, two walls, far wall; true horizontal FOV 70 deg) with EXACT camera motion; `tools/check_walk_oracle.sh <dir>` runs Replay on every clip and checks net yaw/pitch.
Measured with the old similarity fit (shift + roll + scale about the image centre): a camera pointing 25 deg off the walking direction read as **-57 deg yaw** (truth 0), a camera pitched down 20 deg as **-36 deg pitch**, walking while panning 60 deg as **-7 deg** (truth +60).
Cause: forward motion expands the picture about the HEADING point; a similarity fit about the centre reads (1-s)*p as a shift (exactly the size seen: 2.2 px per step).
Fix (`vo::fit_ego`): flow = camera rotation (exact small-angle rotation flow, which grows toward the image edges) + expansion about a searched heading point; with a heading, only the flow component perpendicular to the radial direction is fitted, so any depth is allowed.
A heading is only searched when the picture grows by more than 0.3 % per step; ties go to the heading nearest the optical axis (`AXIS_PRIOR`).
After: straight 0/+2, pitched down 0/+1, side -2/0, walk+pan **+60** (truth 60), pan only +58 (truth 60), hand sway (yaw +-3, pitch +-2, roll +-4 at 1.8 Hz) -6/+10 (drift about 3-6 % of the 200 deg path).
KNOWN LIMIT: walking towards ONE flat wall with the camera 25 deg off: yaw -3 / pitch -11 (about 11-14 deg per 10 s whichever prior is used; rotation and forward motion look alike without depth variation). Real depth from the learned network is the way out (plan step 3).
Field of view: the assumed FOV scales the video degrees. Pan with true 60 deg and true FOV 70: assumed 60 -> 51 deg, 70 -> 58, 80 -> 64, 90 -> 67. So +-10 deg of FOV is about +-12 % of yaw: it cannot explain a factor of 3.
The old `pan_known.mp4` (a flat picture shifted sideways) is not a rotation and now reads about 65 deg, not 79; it stays as a smoke test only.
Second real Replay (Biff sitting and yawing the phone, 2.6 s, step 50 ms, FOV 80, still the OLD estimator): video net -2 deg / path 11 deg, compass swings of +-15 deg; compass 2.97 deg per video deg (FOV 136 deg would be needed), best lag +1460 ms from only 23 overlapping steps (r 0.56, no lag -0.14): too short, the lag search is meaningless there.
The ratio flipped from 0.34 (walk) to 2.97 (sitting): a constant FOV error cannot do that. With no forward motion the old fit has no leak, so a flat video yaw while the compass moves is unexplained: needs T1 (table turn) with Replay on the NEW estimator.

## Perception page (9 Dec 2026, `web/perception.html`, `crates/perception`, plan step 2)
Depth Anything V2 small, metric OUTDOOR, 196x196, imported by `burn-onnx` at build time and run in Rust (burn 0.22) on `flex` (CPU) or `wgpu` (WebGPU) chosen with a button; download, gunzip (`flate2`, pure Rust), network build and drawing are all Rust.
- Standalone crate with its own `[workspace]` and `Cargo.lock` (burn is heavy; root CI does not build it; the Pages workflow does). Build chain: `tools/prepare_models.sh` (python `onnx` + `numpy`: fp32 copy of `web/models/metric_outdoor_196.onnx` into `crates/perception/model/`, not committed) then `tools/build_perception.sh` (cargo build, wasm-bindgen, gzip of the burnpack weights into `web/pkg-perception/`, not committed). wasm-bindgen versions of both lock files must match (the workflow checks).
- Sizes: wasm 13-15 MB (opt-level s, lto, panic abort; the spike's opt-level 3 gave 56 MB), weights 97 MB fp32 -> 57 MB gzip (fp16 weights would break WebGPU adapters without `shader-f16`, so the weights are stored as fp32 and compressed).
- Verified (headless Chromium, sandbox 4 cores, no GPU): loads in about 1 s locally; one 196x196 frame about 2 s on CPU (single thread); WebGPU (SwiftShader software) about 30 s per frame and the SAME depth statistics as the CPU. Against onnxruntime on the same input: nearest 6.31 vs 6.22 m, median 7.67 vs 7.57, p98 10.00 vs 9.88, farthest 15.19 vs 15.06 (about 1.4 % apart, the input resize differs slightly; the spike showed 2e-5 for identical input).
- NOT verified: speed on a real GPU, anything on the phone (test T6 in TESTS.md), memory use on the phone (about 100 MB of weights plus the unpacked copy), metric accuracy of the outdoor model on bike footage.
- Black bars baked into a file (the Grok clip has 88 px each side) are cut by `birdseye_core::bars` (used by Replay and Perception; five frames over the clip, never more than a third of an axis). The network reads a pillarboxed frame as nearer.
- Network input is made by `birdseye_core::resize::rgba_to_planar_area` (area average). The first version (bilinear without averaging) made the depth depend on the working resolution: the same frame auto-cropped vs cropped by hand at full resolution differed 5 % in median depth (7.15 vs 7.52 m); with area averaging 0.6 % (6.73 vs 6.69 m). Held-out check: `f10.png` (with bars) vs `f10_hand.png` (hand crop), `tools/test_perception.mjs`.
- The depth values are only good to a few percent against themselves; the absolute accuracy outdoors is not measured.
- Deployed and checked 9 Dec 2026 (commit 29399a3): the live page serves the wasm (25 MB) and the weights (56.5 MB gz); `BASE=https://biffjezos.github.io/fsd-17/web/ node tools/test_perception.mjs <picture> cpu` gave the same depth numbers as the local run (nearest 6.31, median 7.67). A colon in a workflow step name once made `pages.yml` invalid YAML (no jobs, silent failure): check `yaml.safe_load` before pushing.
- `wasm-opt`, SIMD and multi-threaded CPU done (10 Dec 2026, see the two sections below). Live camera input and the depth size button are done (below).

### Segmentation (9 Dec 2026, `crates/perception/src/seg.rs`, plan step 2)
SegFormer-B0 fine-tuned on Cityscapes (19 street classes), Xenova's fp32 ONNX export (pinned revision 64e537c, sha256 checked in `tools/prepare_models.sh`), imported by `burn-onnx` (the legacy int8 `segformer_b0_ade_q.onnx` was not tried: float export imports cleanly). Fixed-shape copies by `tools/make_seg_models.py`.
Four generated networks share one set of weights (`pkg-perception/seg_cityscapes_b0.bpk.gz`, 13.8 MB; the four .bpk files differ only in the 26 KB header, `build_perception.sh` checks the data): Phone 192x384 and Standard 384x768 (height x width), each also turned around for portrait pictures. UI: button "Segmentation size" cycles the tier, "Run segmentation" runs on the picked picture, overlay in the page.
Import check (held-out): on the same pictures the page (CPU and WebGPU) gives the same class shares as onnxruntime for all four nets; spike at 256x512: max logit difference 3e-5, argmax agreement 100 %.
**Accuracy vs input size, measured on 42 REAL labelled Cityscapes validation frames** (HF `Chris1/cityscapes`, shard validation-00000, kept in the scratchpad only: research-only licence, never commit it; labelIds mapped to the 19 trainIds; `miou.py` is not kept, rewrite from this description), landscape 2:1 frames, onnxruntime:
128x256 mIoU 0.351 (road 0.90) | 192x384 0.454 (road 0.94) | 256x512 0.522 | 384x768 0.603 (road 0.96, person 0.68, bicycle 0.56) | 512x1024 0.681 (road 0.97). Published full-size value for this model is about 0.72, so the pipeline is sound. Road is good at every size; people and bicycles are what small sizes lose.
Tall 1:2 crops (centre 512x1024 of the same frames), so portrait inputs: 256x128 pixel acc 0.90 / mIoU 0.33, 384x192 0.925 / 0.42, 512x256 0.937 / 0.47, 768x384 0.949 / 0.56 (fewer classes per crop lowers mIoU).
Agreement between two input sizes is NOT a proxy for accuracy (512x896 agreed only 61 % with 768x1344 on the Grok frames): object size in pixels changes what the net sees. Always measure against labels.
Cost in the sandbox (4 cores, wasm single thread, CPU): Phone about 0.7 s per frame, Standard about 3.6 s; WebGPU on SwiftShader (software) Phone 6.4 s warm. Native burn `flex` 256x512 324 ms vs onnxruntime 51 ms (multi-threaded). wasm grew only 0.5 MB for the four nets.
NOT verified: speed and memory on the phone (T7), segmentation on bike footage (no labels), the legacy/Grok frames only show plausible output.

### Phone measurement and depth accuracy (9 Dec 2026)
Segmentation on Biff's phone (screenshot, Phone tier 192x384, CPU, warm run): **2900 ms per frame** (sandbox 0.7 s, so the phone is about 4x slower; Standard tier would be about 14 s). A canyon trail was labelled sidewalk (Cityscapes is a city dataset: domain shift), trees and sky were right.
Depth against REAL laser ground truth (DIODE outdoor, 23 frames from three shards of HF `rasul062/diode-wds`, kept in the scratchpad only, research licence, never commit; pixels with mask and 1 < GT < 80 m):
outdoor 196: AbsRel 1.01, delta1 0.15, median-scaled AbsRel 0.52, affine-aligned AbsRel 0.42, Spearman 0.66, median pred/GT 1.57 (the net never predicts below about 6 m);
outdoor 266: AbsRel 0.96, delta1 0.16, median-scaled 0.46, affine-aligned 0.43, Spearman 0.79, fitted slope 0.99 (scale calibrated). Centre crop vs squash made little difference.
**Do not call the 196 px outdoor depth trustworthy**: near range is overshot and the ordering is only moderately right. 266 is better in structure, about 2x the cost. No smaller outdoor net exists.
The 196 and 266 ONNX exports have the SAME weights (264 of 292 tensors identical, the other 28 are biases that differ by fp16 rounding, 1e-5); only the resolution-dependent graph constants and positional embedding differ.
My attempt to rebuild other sizes by grafting weights onto another graph did NOT reproduce the real 266 net (max diff 4.5 m): the mechanism is unproven, so no grafted net is used. Open decision: second depth tier (266) costs another 97 MB download unless the burnpack data can be shared like the segmentation nets.

Biff's phone, same street picture (1024x576, build 24fe9ba, CPU, screenshots): Phone 192x384 warm **2861 ms**, Standard 384x768 warm **13491 ms** (4.7x; sandbox ratio 5.1x). Phone missed the people and the car and found no sidewalk; Standard found people (red), the car, more trees, sidewalk 1 %. This matches the Cityscapes numbers (mIoU 0.454 -> 0.603). Biff's conclusion: more compute gives better quality, "in principle it works"; he considers the steps ahead (3 to 5) the interesting ones. T7 is answered for CPU (no WebGPU, portrait or memory data yet).

### Live camera (9 Dec 2026, plan step 2)
Buttons "Live: depth / segmentation / depth and segmentation" and "Live camera" on the Perception page: back camera (ideal 640x480, no bars to cut), per frame preprocess, the chosen networks, drawing, repeat until Stop; the camera is released on Stop.
Verified in headless Chromium with a fake camera playing a picture (`tools/test_live.mjs <camera.y4m> depth|seg|both`): depth 1.8-2.1 s per frame, segmentation (Phone) 0.75 s, both 2.5 s per frame; the loop overhead is about 20 ms; depth numbers match the still-picture run (nearest 6.1 vs 6.29 m: 4:3 squash vs the still's own aspect), segmentation class shares identical to the earlier still run. The still-picture paths (`tools/test_perception.mjs`, `test_segmentation.mjs`) were rerun after the refactor with unchanged results (the latter needs the picture argument).
NOT verified: any real camera, frame rate and heat on the phone (T8), memory over minutes. Each frame is processed after the last one finished (no frame queue, no frame dropping), so on a slow phone the picture lags by one network time.

### Depth size button (9 Dec 2026, plan step 2)
"Depth size" cycles Phone 196 (the default, 57 MB gz) and Standard 266 (a second 57 MB gz file `depth_outdoor_266.bpk.gz`, downloaded only when chosen; changing the size drops the loaded network, press Load network again). Both are the real exports from the legacy app converted to fp32 (`tools/prepare_models.sh`), generated by `burn-onnx` as two networks; no grafting. wasm 25.9 MB.
Import check (same picture, onnxruntime on the original ONNX with an area-averaged input): 196 page 6.29 / 7.71 / 10.03 / 15.46 m (nearest / median / p98 / farthest) vs ort 6.39 / 7.78 / 10.09 / 15.63; 266 page 7.10 / 12.56 / 21.32 / 24.98 vs ort 7.06 / 12.42 / 21.23 / 23.29 (farthest is a single pixel and moves with the resize).
Cost in the sandbox (CPU, one thread): 196 about 1.8 s, 266 about 4.8 s per frame (2.6x), so on Biff's phone (about 4x slower than the sandbox for segmentation) 266 is likely 15-20 s per frame: not live-capable there. Accuracy vs DIODE laser depth is in the section above (266 orders depth better, Spearman 0.79 vs 0.66; scale slope 0.99).
The same frame gives a median of 7.8 m at 196 and 12.4 m at 266: the two sizes disagree by 60 % on scale, as the DIODE numbers (196 overshoots near range) suggest.

### UI revamp (10 Dec 2026, Biff's request)
Biff asked for the Reality View look: one image filling the screen, speed top left, everything else under a hamburger menu that opens a popup with a left menu and a right pane (model, view = camera/segmentation/depth/render, about, other settings), "cool" looking, Bootstrap 5 only for any imagery. I read "images" as icons: Bootstrap Icons, no other picture files.
`web/perception.html` is now that screen (it keeps its file name so links and tests keep working): full-screen canvas `fsd-view` (object-fit cover; Rust draws the chosen source canvas into it at the camera picture's size), speed from `navigator.geolocation.watchPosition` (m/s to km/h or mph, shown as a dash when the last fix is older than 8 s or has no speed), round camera button, status pill, settings dialog.
Bootstrap 5.3.8 CSS and Bootstrap Icons 1.13.1 are copied unchanged into `web/vendor/bootstrap` (MIT). **No Bootstrap JavaScript**: Biff's rule is no JavaScript except the one loader line, so the dialog, tabs and button groups are plain Bootstrap classes toggled from Rust (`choose`, `show_pane`, `open_settings` in `crates/perception/src/lib.rs`).
The old text outputs live under Diagnostics; the DOM ids of the old controls (`pc-load`, `pc-run`, `pc-seg`, `pc-live`, `pc-file`, `pc-out`, `pc-segout`) are kept, the cycling buttons became button groups with `data-group` / `data-value`, which the tests press with a DOM click. The test servers need `.css` and `.woff2` MIME types or the styles silently do not load (this cost me a wrong diagnosis once).
Behaviour changes: the camera loop runs only what the chosen view needs (camera view = no network); "Depth and segmentation" is a Model setting; the depth network loads itself when first needed; file runs close the dialog and show their result full screen.
Checked in headless Chromium at 390x844 and 820x360 (screenshots of every pane), live depth, segmentation and both with a fake camera; depth, segmentation and live numbers are identical to before the revamp (depth 6.29 / 7.71 m, segmentation road 44 %, vegetation 18 %, car 13 %). NOT checked on a phone: GPS speed (headless has no GPS: the "User denied Geolocation" note is the headless result), touch feel, Android Chrome rendering of the glass blur.
Recorder (now `web/recorder.html`) and Replay (`web/replay.html`) keep their old look (see the 10 Dec round three below for the rename).
Second round (10 Dec 2026, Biff): removed the Tools pane (links to Recorder and Replay; they stay reachable by URL), removed the "What the screen shows" buttons and all grey hint texts from the menu; the view choice is now a vertical glass switch at the bottom left (Input, Depth, Segmentation, Render greyed with a status message); the status line moved to the bottom centre; the round record button became the "Camera off" / "Live" label under the speed (`#pc-live`, tap toggles); Diagnostics and About have Copy buttons (clipboard text starts with the build id and backend). I read "kinks to the other sides" as "links to the other pages" and "cervices hints" as the grey hint texts; if that was wrong, ask. Checked at 390x844 (home, live depth, every pane) and the clipboard in headless Chromium (text arrives with the build id).
About pane statistics (Biff's request, `crates/perception/src/stats.rs`): page open time, camera on/off and total live time and size, whole-frame times, depth and segmentation (runs, last, mean, min, max in ms; load times; network build), GPS (fixes, fixes with speed, last accuracy, top speed), memory (wasm linear memory and, in Chrome, JS heap), device (cores, device memory, screen). "Reset statistics" button. Checked in headless Chromium after a live run (depth mean 1598 ms, segmentation mean 648 ms, whole frame 2302 ms, wasm 269 MB). The wasm memory figure is the size the page has grown to, not live data; useful for the phone memory question (T7, T9).

### Round three (10 Dec 2026, Biff): app is the index, map, video source, tap/hold view selector, no overflow
- `web/perception.html` was renamed to `web/index.html` (the app; the site root redirects to `web/`); the old perception.html is a meta-refresh stub; the Recorder moved to `web/recorder.html`. Tests were updated (`test_recorder.mjs`, `test_camera_fallback.mjs` use recorder.html; the others open `/`). The menu has no links to Recorder or Replay.
- Depth legend (near -> far) moved to the top centre, so it cannot meet the status line.
- **View selector** (bottom left): shows only the active view, a tap cycles Input -> Depth -> Segmentation -> Map (Render skipped until step 5), a 380 ms press opens all five; tapping an item selects it and closes. It expands to the RIGHT in landscape and UPWARDS in portrait (CSS orientation media query). While open, the status line is hidden (`:has`) so they never overlap. Scripted (untrusted) clicks choose directly, which is what the tests use.
- **Map view** (`crates/perception/src/map.rs`): OpenStreetMap tiles (`tile.openstreetmap.org`, dark look through a canvas filter, parent-tile fallback, attribution link shown only in this view), centred on the device at zoom 16 on the first fix, follows new fixes until the user pans, one finger pans, two fingers pan+zoom, wheel zooms. The centre button above the selector is disabled in every other view. GPS runs while the camera is live with speed on, or while the map is shown.
- **Video source**: Input -> Source "Video file" (picking a file sets it). The camera label becomes "Video paused" / "Playing"; frames are processed live while the video plays (loop), no precompute, black bars in files are NOT cut in this mode. Answer given to Biff's question "we only need one frame later, right?": no, ego-motion (step 3) compares consecutive frames and the memory (step 4) accumulates them, so a replayable video source is the repeatable way to test those steps on recorded rides.
- **Layout**: status pill wraps to two lines (clamped), never wider than the screen minus the two corner controls; settings panes hide their scrollbars (swipe still scrolls); on a short landscape screen (<= 480 px high) the settings dialog uses an icon-only menu and a two column grid. `tools/check_layout.mjs` asserts no document scroll, every main-screen element inside the viewport, the selector direction and no overlaps at 390x844, 360x680, 820x360, 820x280, 1640x720 (all pass). Biff's phone in landscape has only about 280 CSS px of height.
- Checked in headless Chromium (`tools/test_map_video.mjs`, fake OSM tiles generated by the test, emulated geolocation, CDP touch events): tiles of zoom 16 around the fix, device dot at the screen centre, one-finger drag moves the dot by the drag, pinch out/in changes the zoom, wheel zoom, centre button, no jump back after a manual pan, centre button and attribution only in the map view, video plays while segmentation runs on it and pauses on the second tap. NOT checked: real OSM tiles (the sandbox cannot reach them), a real phone's touch feel, tile usage policy at scale (the page sends the normal Referer, no API key).

### wasm-opt (10 Dec 2026, plan step 2 remainder)
binaryen version_123 `wasm-opt -O3` (with bulk-memory, nontrapping-float-to-int, sign-ext, mutable-globals, simd, reference-types, multivalue enabled) is a step of `tools/build_perception.sh` (used when `wasm-opt` or `$WASM_OPT` exists; the Pages workflow downloads binaryen).
Measured: wasm 25.96 MB -> 12.79 MB (-51 %); depth and segmentation output identical to the unoptimised build (depth 5.43 / 6.73 / 8.74 / 12.72 m, same class shares); warm depth 196 1.65 s -> 1.55 s (-6 %), segmentation Phone unchanged (about 0.63 s). -Os gave the same size but no speed gain. Not measured on the phone.

### SIMD and multi-threaded CPU (10 Dec 2026, plan step 2 remainder)
**Finding: the CPU build was slow because burn's `flex` backend was built WITHOUT its `simd` feature** (`burn` with `default-features=false` leaves it off; there was no rayon either). Direct dependency `burn-flex = { default-features=false, features=["std","simd"] }` switches on gemm's wasm simd128 kernels.
Measured (sandbox, 4 cores, headless Chromium, same picture, identical output: depth 5.43 / 6.73 / 8.74 / 12.72 m, identical class shares):
| build | depth 196 warm | segmentation Phone warm |
|---|---|---|
| before (no simd, 1 thread) | 1650 ms | 630 ms |
| simd, 1 thread (stable Rust, the `pkg-perception` build) | 520 ms (3.2x) | 264 ms (2.4x) |
| simd + 4 threads (`pkg-mt`) | 320 ms (5.1x) | 175-195 ms (3.4x) |
| simd + 2 threads | 322 ms | 179 ms |
Live loop with the fake camera, depth and segmentation: whole frame 2.3 s -> 0.51-0.58 s. Threads add only about 1.5x over simd alone, and 2 threads were already as fast as 4 here (work too small per layer, or the 4 sandbox cores are shared): the phone (8 cores) is unmeasured, see TESTS.md T12.
**Two builds, because wgpu and shared-memory threads do not combine** (with `atomics` the wgpu/cubecl types are not `Send`, 23 compile errors): `pkg-perception` = stable, simd, WebGPU, single thread (features `gpu`, `simd`, default); `pkg-mt` = nightly (pinned `nightly-2026-12-09` in the workflow), `-Z build-std`, `+atomics,+bulk-memory,+mutable-globals`, shared memory, `wasm-bindgen-rayon` thread pool, NO WebGPU (feature `threads`, `--no-default-features`); its wasm is 2.7 MB (no wgpu) against 12.4 MB.
Threads need a cross-origin isolated page and GitHub Pages cannot send COOP/COEP. So `web/sw.js` (5 lines of unavoidable service-worker JavaScript: importScripts + event wiring) calls `coi_fetch` in `crates/sw` (Rust, standalone crate, `pkg-sw/`), which re-serves every response with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` (credentialless so cross-origin pictures need no resource-policy header).
Flow: the loader line in `web/index.html` loads `pkg-mt` when `crossOriginIsolated` and `localStorage fsd-compute` is not `gpu`, else `pkg-perception` (and falls back to it if `pkg-mt` fails to import). On a non-isolated page the Rust code (`start_isolation`) registers sw.js and reloads once (guarded by a sessionStorage flag, no loops); no service worker support or a failed registration = single-thread simd build, everything still works.
Compute buttons: choosing WebGPU in the threaded build stores `fsd-compute=gpu` and reloads into the WebGPU build; choosing CPU in the WebGPU build of an isolated page removes it and reloads. "CPU threads" (All cores / Half, key `fsd-threads`) reloads too, the rayon pool is created once per page. The camera must be stopped first (a reload kills it).
Details that cost time: the memory must be linked `--shared-memory --import-memory --max-memory` with the four `__tls_*`/`__wasm_init_tls` exports or wasm-bindgen's thread transform fails; the rayon worker imports the package by directory name (`import('../../..')`), which a static server cannot serve, so `build_perception.sh` rewrites it to the file name; `ImageData` cannot be built on a view of shared memory (copy into a `Uint8ClampedArray` first: `image_data()` in lib.rs); wasm-opt needs `--enable-threads`.
Map tiles in an isolated page only load in CORS mode (`crossorigin=anonymous`; map.rs tries that first and retries once plain). `tile.openstreetmap.org` is believed to send `Access-Control-Allow-Origin: *` but that is NOT verified from the sandbox: if it does not, the map shows no tiles in the threaded build (T10 in TESTS.md; `TILE_CORS=0 node tools/test_map_isolated.mjs` reproduces it with a fake host).
Tests: `tools/test_threads.mjs` (plain server without headers: service worker takes over, 4 threads, thread count buttons, WebGPU/CPU build switch, fallback with service workers blocked), `tools/test_map_isolated.mjs` (self-signed fake tile host via host-resolver-rules). The other tests wait for `crossOriginIsolated` (the first load reloads once) and so run on the threaded build; `test_map_video.mjs` blocks service workers (it routes tiles with `page.route`, which a service worker would bypass).

## Ego-motion (plan step 3, 10 Dec 2026, `crates/core/src/ego.rs`, oracle `crates/core/src/bin/ego_oracle.rs`) — BRANCH ONLY, not in the app, not merged to `dev`
Method: Shi-Tomasi corners (20x32 grid) tracked with the pyramidal LK of `vo`; each point lifted to 3D with the METRIC z-depth of the previous picture (bilinear over the valid depth pixels, 300 m when unknown); Gauss-Newton with Huber weights over (rotation, translation), 6 DoF,
then a refit on the points within clamp(3 x median, 1.5, 4) px. Optional per-point weight 1/(1+(rel_err x translation flow / 0.3 px)^2) (`Estimator.rel_err`, default 0.15) because flow caused by the translation is only as good as the depth.
Optional GPS speed prior (`Estimator.speed` = (m/s, dt); ties |t| to speed x dt x a running depth-scale correction). Camera axes x right, y up, z forward. Unit tests: exact recovery, noise + outliers, a wrong depth SCALE changes only |t| and never the rotation.
Oracle: `tools/make_walk_videos.py` with `DUMP=1` renders the seven walk clips with exact pose and exact z-depth (frames after the H.264 round trip); `tools/dump_net_depth.mjs` runs the page's real depth network (Rust, burn, Phone 196) on every frame; `tools/check_ego_oracle.sh <dir>` runs it all (`NET=1` for the real network).
LIMITS were decided before the first run (10 s clips): end rotation <= 3 deg (flat_wall 4), net yaw and pitch <= 3 deg (4), final position error after scaling the path to the true length (what a GPS speed gives) <= 15 % of the path (25 % flat_wall). `--check` exits non-zero when one is missed.
Tracker check first (DIAG=1): the tracked flow follows the exact flow with slope 0.99-1.005 and mean error 0.01 px; the solver on exact flow is exact. A bug found that way: bilinear depth lookup returned "unknown" (300 m) next to sky and gave a 13 deg pitch drift; fixed by averaging the valid corners.
Results (end rotation error in deg after 10 s | speed-scaled final position error in m of a 14 m walk; `2s` = RMS error of the rotation over any 2 s window):
- **Exact depth** (default weighting): straight 2.3 | 0.14, down 1.2 | 0.08, side 4.3 | 0.23, pan 3.6 | 0.14, sway 2.6 | 0.03, flat_wall 3.4 | 0.29, pan_only 1.1. Path length within 1 %, heading error <= 3 deg. Misses the 3 deg rotation limit by up to 1.3 deg on side/pan/flat_wall; position limit met everywhere.
- Depth x1.5: rotation unchanged, path x1.5 (theory confirmed; a GPS speed fixes the scale). Noisy depth (+-15 % smooth + 6 m floor): rotation 3-12 deg, walk_pan/side bad.
- **Depth from the REAL network** (Phone 196, on the synthetic street; every frame): rotation after 10 s 4-15 deg (REL_ERR 0.3: straight 4.0, down 4.1, sway 0.9, flat 6.5, pan 8.9, side 13.8; default 0.15: straight 10.3, down 8.1, side 11.2), 2 s RMS 0.4-3.8 deg; the network's depth is about 2.3x too far on this scene, so the raw path is 2.2-2.5x too long (fixable by speed), heading error 1-7 deg, speed-scaled final position error 0.2-1.1 m of 14 m (<= 8 %: this part meets its limit).
  pan_only (true translation 0) reads 6 deg yaw error with the network's depth versus 1 deg with exact depth: wrong depth lets translation absorb rotation. The GPS speed prior halves that (7.0 -> 2.9 deg) and does nothing for the walking clips (the coupling there is depth STRUCTURE, not |t|).
  **The 10 s rotation limit is MISSED with the real network on 5 of 7 clips whichever weighting (0 / 0.15 / 0.3 / 0.6) is used; no weighting is best on all clips, so the default stays 0.15.** Not declared good.
- Network depth only every 12th frame (it is slower than the camera): about the same as every frame with the network's own errors; with exact depth, stale depth breaks walk_pan and walk_sway (9-30 deg) and flat_wall (7-9 deg). Warping the keyframe depth with the accumulated motion is not built.
- **First REAL clip: table, phone still (10 Dec 2026, Biff's normal camera app, 1280x720 landscape 30 fps, 20.4 s, no sensor log; scored at 640x360, assumed hfov 70, real depth network, `tools/dump_net_depth.mjs`).** Limits decided before the run: net rotation <= 1 deg and total estimated travel <= 0.5 m over the still part.
  First read 1.9 deg (pure pitch) and 0.76 m: a direct phase-correlation check (frame 0 against later frames) showed the phone moved 13 px (about 1.6 deg) in the LAST 3 frames (the hand reaching to stop the recording), so the truth is "still" only up to frame 606; the first 60 frames also settle by 0.7 px. Scored on the first 600 frames (`NMAX=600`): **rotation 0.57 deg (pass), travel 0.58 m (just over)**; per-step noise 0.013 deg rms, 2 s windows 0.07 deg. With the stillness gate `Estimator.still_px` (median movement of the tracked points below 0.1-0.2 px = no motion): **0.13 deg and 0.07-0.11 m (both pass)**. The gate never triggers on the rendered walk clips (their results are identical with and without it). Default of `still_px` is still 0 (off) until a moving real clip exists. Lesson repeated: check the truth of a "still" clip before blaming the estimator.
- **Second REAL clip: walk with the phone held fixed (10 Dec 2026, Recorder, 720x1280 portrait 30 fps, marks at 1.25 s and 31.57 s, 30 s, park path, distance NOT given; log has no gyro, 5 poor GPS fixes (12-18 m) with speed 1.0 and 1.9 m/s, compass).** Scored at 360x640 between the marks (frames 37-946), real depth network, assumed hfov 43 deg (the 70 deg long-side landscape value turned to the short side; 55 also tried).
  Limits decided before the run: net yaw and pitch each <= 5 deg over the walk, displacement direction within 10 deg of the starting viewing direction. **Declared test FAILED**: marks-to-marks yaw +35 / pitch +40 deg (REL_ERR 0.15; 0.3: +31/+32; hfov 55: +42/+48), path about 3x too long (est 137 units for about 30-40 m; the network's depth is too far), displacement 17 deg off the starting direction.
  Where the error sits (series per frame via `SERIES=<prefix>`): +15 deg yaw between 2 and 4 s (the compass saw about +8 deg in the first 2 s, so part of it may be real: the walker starting and the thumb on Mark), a steady stretch, and a 20-40 deg swing in the last 3 s (the thumb pressing Mark 2, same artefact as the end of the table clip). Scored on 4-27 s only (a window chosen AFTER seeing the series, justified by the table clip, so NOT a pass of the declared test): yaw +1.3 / pitch +4.8 deg with REL_ERR 0.3 (+3.5 / +13.1 with 0.15, pitch +24.6 with hfov 55); compass over the same window: bearing about -0.5 deg, elevation about +5 deg. So with REL_ERR 0.3 and hfov 43 the video and the compass agree within about 4 deg over 23 s; with 0.15 the pitch is off by 8 deg. Pitch depends strongly on the assumed field of view and the depth weighting: one clip cannot pick them.
  Open: the real hfov of the Recorder camera in portrait (T-test: a still target of known width at known distance), the walked distance (scale), whether the first 2-4 s contain a real turn.
- **Third REAL clip: indoor station hall walk, 30 counted steps (about 20-25 m, Biff: "20-30 m"), phone held fixed, Recorder, 720x1280, 20 s, marks at 0.95 s and 19.01 s, compass only (GPS 49-100 m accuracy), a person walking in view (10 Dec 2026).** HELD-OUT test: everything was fixed before the run from the previous clip: REL_ERR 0.3, hfov 43, window mark1+3 s .. mark2-3 s (3.95-16.0 s, 12 s), limits yaw and pitch <= 5 deg, path 10-25 m.
  **FAILED**: yaw +8.9 deg, pitch +11.5 deg (REL_ERR 0.15: +9.4 / +15.8); path 59.5 units in 12 s where about 14 m is expected (4x too long, the depth network overshoots). Compass over the same window: bearing +15 deg (noisy: -21..-2 deg, steel hall), elevation +0.6 deg. So yaw agrees in sign with the compass (+9 vs +15), pitch is 11 deg off. Displacement elevation +12.5 deg (expected about +5: the camera is tilted about 5 deg down while the walk is level).
  **Pitch depends strongly on the assumed field of view**: hfov 30 -> -1.7, 35 -> +1.5, 38 -> +5.3, 43 -> +11.5, 50 -> +25.9, 60 -> +40.0 deg (clip 3, 12 s); yaw barely moves (+8.6 to +11.0). Clip 2 (the first walk), 4-27 s: pitch +2.6 (hfov 30), +6.6 (35), +10.1 (38), +4.8 (43), so it is noisy and not monotonic there; its compass elevation change is about +5. A field of view near 33-37 deg (short side) would fit clip 3 and roughly clip 2; this is fitting, NOT a measurement: needs T14 (a known-width target at a known distance).
  Conclusion for step 3 so far: with real footage the yaw drift is 4-15 deg per 12-25 s and the pitch drift depends on a field of view that is not known; the rendered-clip limits are not met on any real moving clip. Translation scale: depth overshoot of 3-4x on both real clips, so a GPS speed (outdoors) is needed for metres; indoors there is none.
- **Batch of real clips, 10 Dec 2026 afternoon (Biff: walks outdoors + train rides with the phone against the window; all Recorder, 720x1280, 30 fps, marked; some marks wrong).** Protocol fixed BEFORE running (same for every clip, `scratchpad/score_clip.py`, not kept): frames between the marks, window = mark1+3 s .. mark2-3 s, real depth network, hfov 43 (35 also shown), REL_ERR 0.3 (0.15 also shown), references = compass bearing (noisy, magnetometer) and compass ELEVATION (from gravity, more trustworthy than the bearing), GPS speed for scale, GPS course only when fast (at walking speed it is garbage: -150 deg change reported on a straight path). Pre-decided limit: yaw and pitch within 5 deg of the reference.
  | clip | window | est yaw / pitch (REL 0.3) | compass bearing / elevation | est path vs GPS path |
  |---|---|---|---|---|
  | walk 2 park (earlier, 4-27 s) | 23 s | +1.3 / +4.8 | -0.5 / +5 | - |
  | walk 3 station hall | 12 s | +8.9 / +11.5 | +15 / +0.6 | - |
  | 153841 outdoor path, rain | 11.7 s | -4.5 / -16.5 | -0.5 / -0.7 | no GPS |
  | 153323 curved path | 13.9 s | -0.9 / -13.4 | +1.6 / +1.0 | 6.0x |
  | 151957 straight road | 6.7 s | -1.4 / -6.2 | -4.3 / -5.2 | no GPS |
  | 153710 path, GPS 1.0 m/s | 12.4 s | -8.5 / -16.7 | +1.8 / -1.4 | 5.9x |
  Reading: **yaw is within 2-6 deg of the compass on 5 of 6 walks (10 deg on one); pitch agrees with the gravity elevation on 2 of 6 (walk 2, 151957: 0.2 and 1 deg) and is off by 11-16 deg on the other 4 with changing sign (+11 / -16 / -14 / -15). A wrong field of view therefore does NOT explain it (35 deg changes it by 2-6 deg only).** Cause unknown; hypothesis NOT tested: the depth network's 6 m floor and overshoot flatten the ground in the lower image, which biases forward-motion flow into pitch.
  **Scale: the estimated path is 5.9-6.0x the GPS path on both walks that have a GPS speed** (depth network overshoot, stable factor; a GPS speed corrects it outdoors).
  **Trains (151307 at 23 m/s, 150903 at 13 m/s, also 151144 at 21 m/s and 151119 at 16-20 m/s not scored): the estimator fails** (inliers 34-37 % against 90-98 % on walks, yaw +89 / -70 deg for a true course change of about 0): sideways view, 6-20 px per frame at 360 px width and more for the tracks, motion blur, glass reflections, another train passing. The tracker (3 pyramid levels) cannot hold it at 30 fps. These clips are valid as a stress test but not as an accuracy test of the estimator; GPS speed was good (23.2 / 13.1 m/s) so they can score a scale prior if the tracker is ever made faster-motion capable (more pyramid levels, 60 fps, or tracking on a smaller picture).
  Verdict step 3 so far: still-camera and yaw on walks are usable (reference-limited), pitch and metric scale are not reliable without a better depth or a gravity/GPS correction, fast sideways motion fails. NOT in the app.
- **Frame rate matters**: every 3rd frame (8 fps, 3x larger steps) with the real network: rotation 5-20 deg, inliers 75-89 % instead of 98 %. The tracker wants steps of a few pixels, i.e. 20+ fps on a bike.
- Architecture finding: depth and segmentation inference block the main wasm thread for 0.3 s (Phone) to 4.7 s (Standard on Biff's phone), so ego-motion at camera rate while a network runs is impossible in the current page; it needs the networks in a worker (or the tracker in one).
Not done: depth warping, compass/GPS fusion to bound the rotation drift (the plan calls for it), integration into the page, anything on real footage (T1/T2b still not run by Biff, T13 added). Roll-leaks, lens distortion and rolling shutter are not in the oracle.
Known measurement caveat: the synthetic street is not the network's training domain (it measures 196 outdoor depth about 2.3x too far here); a real ride may look better or worse.

## Build and environment quirks
- `rustc 1.97`; CI uses stable clippy with `-D warnings`. wasm-bindgen CLI version must equal the one in `Cargo.lock` (the Pages workflow downloads it).
- burn 0.22: CPU backend is `flex` (`ndarray` is deprecated); GPU is `wgpu` (+ `webgpu` feature for browsers). ONNX import crate is `burn-onnx`.
  Readback in the browser must be async (`into_data_async`). The weights file of an imported model can be loaded from bytes (`LoadStrategy::Bytes`).
- The sandbox has 4 cores, no GPU and no Vulkan driver. Headless Chromium exposes WebGPU through SwiftShader only with
  `--enable-unsafe-webgpu --enable-features=Vulkan --use-angle=swiftshader --use-vulkan=swiftshader --enable-unsafe-swiftshader`
  and only on a secure origin (`localhost` works, `about:blank` does not). It is slow and has no `shader-f16`.
- Outbound network from the sandbox reaches only github.com, huggingface.co and crates.io index/static hosts.
- `web/models/` (328 MB) comes from the legacy app and is not published by the Pages workflow. The fp16 weight storage in those ONNX files is
  what breaks WebGPU adapters without `shader-f16` (see the spike README).
- A very long heredoc containing JavaScript template strings tripped the tool safety check once; write such files with the file tool.

## Deployment (Biff's rules)
- GitHub Pages deploys from `dev` (`.github/workflows/pages.yml`: builds the wasm with the wasm-bindgen CLI matching `Cargo.lock`, publishes `index.html` + `web/`). The site is `https://biffjezos.github.io/fsd-17/`.
- **RULE (Biff, 9 Dec 2026): nothing is merged into `dev` unless it significantly improves the app and the improvement was measured.** Work stays on its own branch until then;
  no PRs to `dev` for small tweaks, refactors or unverified fixes. Biff cannot run a CLI or test on his phone except through the deployed page, so a testable UI is the exception he asked for.
- The legacy photogrammetry app (and its long list of tuning notes, Dec 2026) still lives in the history of `origin/dev` before the restart and under the tag `legacy-v1`; it was deleted on purpose.

## Working rules added 9 Dec 2026 (Biff)
- Stick exactly to the plan. After EVERY push or merge, tell him a short to-do / done list of the plan steps.
- Scale down for the phone: the product must run on a budget Android phone, so compute is a design input. Every network gets a phone-sized setting (input size, frame rate, number of threads, weight size), chosen by a UI button, and the cost is measured (ms per frame, MB of weights and memory) before it is called good. The 8-core PC is the test machine for speed; the phone is the target.
- Check workflow YAML parses (`python3 -c "import yaml;yaml.safe_load(open('.github/workflows/pages.yml'))"`) before pushing: a `: ` inside an unquoted step name silently produced a run with no jobs.

## Tests for Biff (standing rule, 9 Dec 2026)
- Biff cannot always test (night, cold). **Everything that needs his phone goes into `TESTS.md` in the repository, on GitHub. NOT inside the app** (he said so explicitly: a tests page in the app was removed again).
  Add a test there whenever a new feature needs real-phone data, and keep building meanwhile: nothing waits on the list.

## Target technology (Biff, 9 Dec 2026, said twice, angrily): NO ALTERNATIVES
- The app is "Tesla's FSD Reality View (he now says FSD 16), scaled down", with **the same technology**: a learned vision network produces shared features from the camera, and a learned generative model redraws the scene from a virtual overhead camera.
  Do not replace any part of that with a classical shortcut (ground-plane projection, photogrammetry, hand-made occupancy rules) and do not propose "do this instead". Classical code may only be a measuring tool or a test oracle, never the product.
  A ground-plane top-down projection (`ground.rs`) was started on 9 Dec and thrown away unmerged because of this.

## Name and branch (Biff, 9 Dec 2026)
- The app is called **Full Space Drama 17 (FSD 17)**. "birdseye" survives only as internal crate and file names (`birdseye-core`, `birdseye_recorder.js`); renaming those is not worth the churn.
- Work happens on `dev` (the default and deploy branch). Ignore `main`.
