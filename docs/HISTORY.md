# History: what was tried and did not work

This page keeps the failed attempts, so nobody (including us) repeats them. Dates are 2026. Numbers come from the project notes
(`CLAUDE.md` has the long version with every limit that was set before a run).

## The first app (legacy, up to 9 Dec)

A photogrammetry pipeline: monocular depth fused into a scene, many stages tuned by eye.
It was deleted on purpose and lives under the git tag `legacy-v1`.

| Attempt | What happened | Lesson |
|---|---|---|
| Recover the focal length from reprojection error | the error is flat from 40° to 75° on a 4 s clip | the field of view has to be measured with a known target (an A4 sheet gave 68.8° on the long side) |
| Fuse metric depth into a photogrammetric scene | the network's depth is 8-9 % off at 2.6 m and a plane-sweep refinement hardly moved it | the depth network is the limit, not the fusion |
| "Plane thickness" as a quality number | contaminated by real scene structure | define the metric and the held-out test **before** changing code |
| Judging a stage by looking at pictures | stages looked fine and were not | measure first |

## Perception (9-11 Dec)

| Attempt | What happened | What we do now |
|---|---|---|
| Outdoor depth network at 196 px, trusted for metres | on laser ground truth AbsRel 1.0; it never predicts below about 6 m; near things read 3-14x too far | a camera height gives the metric scale; the indoor network for rooms |
| Indoor network on a plain door at 0.89 m | read 2.9-3.5 m | the metric scale of a single picture cannot be trusted at close range |
| Segmentation on a trail | Cityscapes is a city dataset: a canyon trail was "sidewalk" | the street classes are good, anything else is a guess |
| burn + cubecl for the networks | cubecl auto-tunes by running every candidate kernel several times without waiting; on Windows a card is reset after about 2 s and every later call says "the device is poisoned" | own engine `fsd-nn`: ONNX read directly, fixed kernels, every submission small and waited for |
| Single-thread CPU build | page frozen for seconds per picture | CPU worker with threads next to the WebGPU page |
| Several fallbacks (CPU when the card fails, single-thread build, smaller camera sizes) | hid errors and made the wrong thing look like it worked | **no fallbacks**: show the error |

## Ego-motion (10 Dec)

| Attempt | What happened | Next |
|---|---|---|
| Similarity fit about the picture centre | forward walking read as a 57° yaw | fit rotation plus expansion about a heading point (fixed on the rendered oracle) |
| Pure vision rotation on real phone clips | yaw within 2-6° of the compass on walks, pitch off by 11-16° on four of six | the phone's gravity direction bounds pitch and roll (built) |
| KITTI at 10 Hz | tracker follows 6 % of the true flow (steps of 0.7 m) | the tracker wants a few pixels per step: bike speed at 30 fps is fine |
| TUM RGB-D with Kinect depth | about 0.5° of noise per step, 30-70° off after a few seconds | fuse gravity and compass as slow references |
| Trains seen through a window | inliers 34-37 %, yaw wrong by 70-90° | a stress test, not an accuracy test |
| The phone's gyroscope | `rotationRate` is null on this phone | rotation has to come from the video |

## The overhead memory and its drawing (10-12 Dec)

This took the most tries. All of them were "a grid of cells or boxes, coloured by class or by what the camera saw":

| Attempt | What it looked like | Why it failed |
|---|---|---|
| Coloured cells and boxes on a 25 cm grid | columns and slabs; no street you recognise | a cell holds one colour: a face of a house is one flat colour |
| Wall tiles (6-25 cm) on the boxes | better walls, stripes in the street, colours that never settle | the budget of patches went to far walls; each view blended into a running mean |
| Finer cells (12, 6 cm) | the same pixels repeated | the depth picture is 196-266 px: one pixel covers 9-38 cm of road at 5-10 m |
| Colour modes per segment (classes, camera, learned, hidden) and a pile of settings | nobody could tell what a setting did | one drawing, no modes |
| Judging the render by numbers | the numbers passed, the picture was bad | **Biff judges by eye**: a render must be recognisable |
| **What works (from 12 Dec)** | the street, the tram, cars and pot plants are recognisable | every picture becomes about 26,000 small coloured patches in the world, drawn with a z-buffer; the newest picture wins; people are drawn only from the newest picture |

Remaining defects of that render: black holes where nothing was seen, streaks on walls at depth jumps, tilted walls, thin ground lines.
The cleaning network below is the attempt to fix them.

## The small learned ground renderer (11 Dec)

Idea: a ground cell seen far away is seen again near a few seconds later, so the near view is a free training target for the far view.

| Attempt | Result |
|---|---|
| Regression net (1.2k, 3.6k, 340k weights) | every size only matched a plain per-channel gain and offset of the far colour (the best simple baseline). Not better |
| Diffusion, predicting the noise | error 3x worse than the baseline; the net did not use the far view |
| Diffusion on the residual | error halved, still 1.5x the baseline |
| Diffusion predicting the clean residual | 7 % under the baseline on one test set, but not on the fixed patch set (25 % over) |
| Biff's own phone-trained model on my clips | scored like a constant colour: it learned his place and day |
| Test tooling: a fixed patch set, a shuffled-target control, one metric decided in advance | this is what made the results trustworthy; it stays |

Reading: with about 100 training patches the limit is data, not network size.

Removed on 12 Dec 2026 (the trainer, its settings Regression and Diffusion, the patch files and the training label). It showed nothing in the Render view since the triangle surfaces; the code is in git history before that commit.

## Quality of the pictures themselves

| Attempt | Result |
|---|---|
| Offline render at 6 cm | looks like the photo from the original viewpoint **by construction**; from a new viewpoint it shows holes and streaks |
| Counting colours in a screenshot as a metric | did not separate the modes |

## Training pairs and the cleaning network (12 Dec)

The render of the earlier pictures seen from the camera's new pose is compared with the picture the camera really took there.
That is a training pair for free, with no labels. See the README for how it works.

| Attempt | Result |
|---|---|
| First held-out test with the held-out block inside a synthetic (rendered) clip | the cleaned error equalled the raw error to the first decimal for 500 steps: nothing to learn there (almost no holes, errors from pose drift that no local network can know). The test set was wrong, not the net; the order of the clips was changed so the held-out block lies in the real street clip |
| Same test, held-out block in the real street clip, 77 training pairs, 1,500 CPU steps | cleaned 19.1 against raw 23.8 (limit set before: at most 0.90 x raw: pass); holes 81.8 to 25.1; pixels that had a patch 18.4 to 18.5 |

| Short run for the README stills: 600 steps on the same data | cleaned 21.5 against raw 23.8: the limit (21.4) is missed by 0.1; holes 81.1 to 47.9. So 600 steps is not enough, 1,500 is |

What it has not shown: any improvement on pixels that already have a patch (the streaks, the tilted walls), and anything on a different place. One clip, 77 pairs.

## Surfaces, the card and the speed ideas (12 Dec)

| Attempt | Result |
|---|---|
| Loose squares sized for the original viewpoint | from another angle the ground and walls broke into the picture's rows and columns (gaps along the viewing direction, steeper the more grazing the surface: about 7x too small a footprint on the ground at 10 m). **Replaced by triangle surfaces** |
| Triangle surfaces on the CPU rasteriser | continuous surfaces, 22-28 ms for 257-353k triangles in the sandbox; walls smear along the viewing direction where the depth is poor (a rubber-sheet look) |
| The same triangles on the card (WebGPU) | the same picture (0.6-1.0 % of pixels lit differently, colour difference 3.1-3.4 of 255); speed on a real card not measured. A headless browser cannot show a WebGPU canvas at all (even a plain clear colour in a plain page), so the test reads an offscreen texture back |
| A second kind of training pair: far baseline (two old pictures) | gives the cleaning network bigger gaps and stretches to learn; far held-out error 31.0 to 18.7 |
| Cleaning network, 3,500 steps | near 24.3 to 13.7, holes 45.6 to 6.1, but pixels that already have a patch do not improve (16.1 to 16.7): it fills, it does not straighten |
| Relaxed-SIMD fused multiply-add in the matrix kernel | the instruction is in the build; segmentation Phone 263 to 236 ms (-10 %), depth and the Standard sizes within noise. **Not shipped**: a browser without relaxed SIMD would fail to load the page for a gain that could not be separated from noise |
| Feeding one colour channel, every second row | one channel saves under 1 % (only the first layer reads colour); every second row halves the cost but squashes objects the networks were not trained on |
