# The networks of FSD 17: what to build, train and apply

Written 13 Dec 2026 for Biff. This is a plan and a record of research, not a result. **Nothing in the cleaning-network part has been
trained to the goal yet.** Every number is marked: *measured* (from a run recorded in CLAUDE.md or in this session), *derived* (arithmetic
on the code or on published figures) or *estimate* (my reasoning, not run). Web facts come from the search results listed at the end;
the pages' full texts were mostly not read, only the summaries, so check a detail before relying on it.

## 1. The goal (from CLAUDE.md, unchanged)

1. Every object that blocks the camera leaves a **hole** in the render. Every hole **inside** the scene is filled, however large, with
   **texture**, so the whole 3D render looks like a real camera view (Tesla Reality View, scaled down). A smooth grey or average colour is
   a failure.
2. Every object has a **backside**. Rotating the render must not show a hollow front: a network has to predict the side the camera never saw.

## 2. What exists today

```
camera / video ──► depth network ──┐
                 ► segmentation ───┤──► tracker (pose) ──► memory of pictures ──► triangle render ──► cleaning network ──► screen
                                   │       (classical, not learned)                  (8 kept pictures)       (the only part we train)
```

| part | network | parameters | status |
|---|---|---|---|
| depth | Depth Anything V2 metric Small (default) | 24.8 M (published) | frozen, published weights, Apache-2.0 |
| depth, larger | Depth Anything V2 metric Base | 97.5 M (published) | frozen, **CC-BY-NC**, loaded from Hugging Face only |
| segmentation | SegFormer-B0, Cityscapes | 3.7 M (published) | frozen, published weights |
| cleaning network v2 | 8 dilated 3x3 convolutions, 48 channels, 9 inputs | 129,939 (derived from the layer list) | **training now**, L1 regression, no depth output |
| cleaning network, U-Net | 4 scales, skip connections, 4 outputs (colour + depth), diffusion objective, 14 inputs | 528,220 (derived from `layers_unet`) | built, **untrained** |

Totals: with Small depth about 29 M, with Base depth about 101 M. The U-Net **replaces** the v2 network (it is the next shape of the same
cleaning network, not a fifth network), so the total with the U-Net is about 29.2 M (Small) or 101.7 M (Base). Counting both, as the question
was first put, adds 0.13 M: 101.9 M. The cleaning part is below 1 % of the parameters.

Files: depth weights 99 MB (Small) / 390 MB (Base), fp32; SegFormer 15 MB; cleaning network 0.5 MB.

### What the cleaning network does today (measured, 13 Dec 2026, rented Quadro P2000, 2,319 steps, 114 pairs, 20 held-out crops)

| | raw render | cleaned | hole pixels, raw → cleaned | pixels that had a patch | against ANOTHER picture's truth |
|---|---|---|---|---|---|
| near pairs | 17.2 | 13.6 | 59.8 → 23.9 | 11.9 → 12.3 | 26.4 |
| far pairs | 34.5 | 18.7 | 61.2 → 24.0 | 17.0 → 15.3 | 25.2 |

(colour error 0..255, lower is better.) It uses the render (the other-truth control is clearly worse), it helps in holes and does not change
the rest. Only 20 crops, one place: not a general result. The fill is an L1 regression: it paints the **average** of what could be there.

What that looks like (our own pictures, in this repository):

- `docs/img/cleaning-before-after.png`: left, the patch render with holes in grey (walking figures cut out); right, the network's fill after 600
  steps. The holes become soft, darker, smeared silhouettes: the **right colours, no texture**. This is exactly the "average" failure the goal forbids.
- `docs/img/render-squares-vs-mesh.png`: the triangle surfaces. Holes behind objects (dark patches at the bottom right) are what the cleaning
  network has to close, and the walls smear along depth where the depth is unsure.

## 3. One big network, or separate ones?

**Separate, for now.** Reasons:

1. Depth and segmentation come with published weights trained on far more data than we have (Depth Anything V2: tens of millions of images in
   its paper; Cityscapes for the segmentation). Retraining them end to end would lose that. They stay **frozen**.
2. Between them sits geometry that is not learned (tracker, memory, triangles, render). A gradient does not pass through it, so there is nothing
   to train end to end.
3. The parts have different targets and data: the cleaning network trains on our own pairs (render against the real next picture).
4. End to end is what Tesla reports: a generative model of roughly 1 billion parameters (secondary reports, not a Tesla paper) fed with the
   car's vision features, trained on fleet data. That needs data and compute we do not have (section 8).

**Later, once each part works:** (a) feed the cleaning network the frozen depth and segmentation features as extra input channels (cheap, the
big networks stay frozen); (b) distil a larger teacher into the small network (section 5, option C); (c) fine-tune everything together only
if (a) and (b) leave a measured gap.

## 4. The network to build

### 4.1 The cleaning network (colour + depth, generative)

Architecture, as built (`crates/core/src/cleantrain.rs`):

- U-Net of 3x3 convolutions, four scales (full, 1/2, 1/4, 1/8), skip connections, widths 24 / 48 / 72 / 96, dilation 2 and 4 at the bottom,
  14 inputs (render colour 3, hole mask 1, inverse depth 1, kind of surface one-hot 4, noisy correction 4, noise level 1), 4 outputs
  (3 colours + depth). 528,220 weights.
- Objective: diffusion (x0 prediction, L2, cosine schedule), sampling by 8 DDIM passes from noise fixed by pixel place, so the fill does not flicker.
  Why diffusion and not L1: the goal is texture; an L1 or L2 regression can only paint the average (Section 2, the picture on the right).
- The depth output is what turns a filled hole into **polygons** (`FillGeom` → `render::fill_mesh`), so a filled hole is geometry that can be
  rotated, not a flat patch of colour.

Derived cost of this network (per full-resolution pixel, counting each layer at its own scale): **65.8 k multiply-adds** (the weights number 528 k,
but the 1/8 scale layers run on 1/64 of the pixels). One pass over a 192 x 177 picture (34 k pixels) = **2.2 GMAC**; the 8 DDIM passes of one
fill = **about 18 GMAC**. The current v2 net costs 129.6 k MAC per pixel, so the U-Net is **half** the v2 net per pass.

What to expect (estimate, nothing trained): a diffusion model of 0.5 M weights is tiny. Expect a plausible, textured continuation of nearby
surfaces (road, wall) in small and medium holes, and noise-like or repeated texture in large ones. It will not invent a believable car rear
from 0.5 M weights; that needs priors learned from many cars (4.2). Published large models (1 B parameters) are far better; what a small one
reaches is unknown until measured.

### 4.1b Can the U-Net learn geometry, so a filled car is not flat? (Biff's question, 13 Dec 2026)

**Partly yes, and the limit is in how the geometry is stored, not in the network's size.**

- **What it can learn now.** The fourth output is a depth value per filled pixel, so a filled hole gets a **surface**, not a flat
  sheet: a person-shaped hole in front of a wall gets depth that follows the wall; a hole in the side of a parked car gets depth that
  follows the car's flank, if the training pairs taught it that. The polygons are then built from that depth (`FillGeom` →
  `render::fill_mesh`), so seen from a slightly different angle they have the right outline and bulge.
- **What the depth is trained against.** The pairs carry the depth of the real next picture (`Sample.truth`), and that depth is the
  depth *network's* estimate, not a laser measurement. So the learned shape is as good as that depth: right ordering, a scale that can be
  off by 2-6 x (section 6). It will resemble a car's shape only as far as the depth network's cars do.
- **What it cannot do with one depth value per pixel.** The depth is seen **from the camera's own position**: one surface per pixel. A car
  has a near side and a far side, and a single depth map holds only the near one. Rotate the render by 90 degrees and the far side, the
  roof's other half, the rear are missing, however well the U-Net fills the visible part. That is the "hollow front" of goal 2.
- **What would make the polygons resemble the whole shape.** The output must have more than one layer, or be object-based:
  1. **Layered depth** (several depth and colour values per pixel: front surface, the surface behind it, and so on; the layered-depth
     representation of *3D Photography using Context-aware Layered Depth Inpainting*, section 5.4). The U-Net gets 4 more outputs per
     layer. Cheap to add; it learns what lies *behind* a visible surface, which is what a hole behind a person or a car's far side is.
  2. **An object head** (option B below): for each segmented object, a small network predicts a coarse 3D extent (for example a depth
     range or a few extra layers) from the crop's class, depth and colour. This is the part that can learn "a car is a box with rounded
     corners, about 4.5 m long".
  3. **A 3D (voxel or point) output**, as in the single-image-to-3D models of section 5.3: the most capable and the heaviest; not before 1
     and 2 have been measured.
- **Training data it needs.** The truth for the far side of an object exists only where the camera later sees that side (a walk past a
  car, a loop around it, a dataset of objects from all sides): the pairs must pair "earlier pictures that saw the near side" with "a later
  picture, or a later depth map, that shows the far side". Without such pairs the extra layers learn nothing (they would just copy the
  front surface). So the geometry question and the data question (section 5) are the same question.
- **Test.** Held-out objects: rotate the render of a car the camera passed, compare the filled layers against the later real depth and
  colour of its side and rear (section 8, point 5). Score the **outline** (silhouette overlap) and the **depth error** separately from the colour.

### 4.2 The unseen side of objects (goal 2): the part that is not solved

A 2D screen-space network only sees the render's pixels: colour, hole, depth of the *visible* surface, kind of surface. A backside depends on the
object's extent behind the visible surface, which none of those carry. So a 2D U-Net can learn "what the rear of a car usually looks like next
to this front" as a **flat colour guess**, not a 3D shape. Three ways forward, from cheapest:

- **A. Train the same U-Net on pairs where the camera later passes the object** (walking footage; section 5.1). Gives side views for
  objects passed close by; rear views only when the walker goes past the object. Cheapest, already half built (`Frame.pair_v` keeps the
  surfaces of every object that blocked the view). Needs a longer pair span than today's: the pairs use the newest 8 pictures (about 4 s of
  clip at the usual pacing), so one pass of a car shows at most about 50 degrees of new view per pair.
- **B. Add object-level geometry**: a second small network, given a crop of one segmented object (class, depth, colour), that predicts a
  coarse **3D extent and the hidden-side colours** (an object-centred approach). More work, closer to what the goal needs; cost and
  quality unknown.
- **C. A teacher on the server**: run an existing single-image-to-multi-view model on object crops, offline, on a rented GPU, and train the
  small network on its output (distillation). Teacher output is a guess, not truth, and the licences matter (section 5.3).

Recommended order (not decided with Biff): A first, then measure; B only if A's held-out score on objects shows the 2D shape is the limit.

## 5. Source material (training data)

### 5.1 Own walking footage, mined automatically

Every pair (earlier pictures re-rendered at the new pose, against the real new picture) already contains the holes that objects leave and
the surfaces the walk reveals. No clip needs to be found by hand: run unedited walking footage through the app (server mode) and **keep the
pairs whose holes touch person, car, pole or tree pixels**. Walking close to parked cars (1-3 m, phone in landscape) shows front, side and
rear within one recording; recordings of the same object are never joined (poses are per clip). This filter is not built.

### 5.2 Real footage of objects from all sides

- **Own loops**: one slow loop, 20-40 s, around a static object at 2-3 m; 20 different objects (10 minutes) is a first test with 4 objects
  held out. Many different objects beat many loops of one.
- **MVImgNet**: 6.5 M frames, 219,188 videos, 238 classes, with object masks and camera parameters; follow-up MVImgNet2.0 (about 520 k objects,
  515 categories). Licence: **not confirmed**, a secondary source says CC BY-NC 4.0 for the code and its own terms of use for the data.
- **CO3D**: about 1.5 M frames, nearly 19,000 videos, 50 COCO categories, camera poses, point clouds; **uCO3D** (2025): 170 k videos,
  1,000 LVIS categories, 360-degree videos with cameras and Gaussian-splat reconstructions. Licences **not found**: check the repositories.
- Domain gap: these are object-centred videos, often isolated or on a table, not streets. Expect them to teach object shape and backs, not
  street context.

### 5.3 Synthetic and teacher models (licences matter for shipping a trained network)

- **Objaverse** (800 k 3D objects; dataset ODC-By, per-object licences: about 721 k CC-BY 4.0, 25 k CC-BY-NC, 52 k CC-BY-NC-SA, 16 k CC-BY-SA,
  3.5 k CC0 per one card; an older card differs): render from all sides with exact truth, keep only objects with a permissive licence.
  Rendered style differs from photographs.
- **Teachers**: SV3D (orbital video from one image; licence "sv3d-nc-community", non-commercial), Stable Zero123 (non-commercial research
  licence; the "C" variant trained only on CC-BY and CC0 objects), TRELLIS (MIT, but a dependency was flagged as non-commercial), Zero123++
  (licence not checked). Output of a non-commercial teacher may restrict what we can ship: **decide before generating anything.**
- **The depth Base network is CC-BY-NC**: already the case today; the repository stores only graph files, the weights come from Hugging Face.

### 5.4 Related work to read before building (not downloaded, links only)

- Shih et al., *3D Photography using Context-aware Layered Depth Inpainting* (CVPR 2020): fills disocclusions with colour **and depth**, the same
  job as our depth output. Figures in the paper show what such fills look like.
- Suvorov et al., *LaMa* (WACV 2022): large-mask inpainting with Fourier convolutions, a receptive field over the whole picture; relevant
  because large holes need global context, which our 1/8 scale only partly gives.
- Adversarial diffusion distillation (SDXL-Turbo) and consistency models: few-step or one-step generation, the way to cut our 8 passes to 1-2.

## 6. Limitations (read these before expecting anything)

- A fill is a **guess** from learned priors, never a measurement. Real hidden surfaces differ from it.
- Small network, small data: 130 k to 530 k weights, a few hundred pairs so far. Held-out scores so far rest on 20 crops of one place.
- Depth is only as good as the depth network: it overshoots scale (outdoor 3-6x on park paths), compresses near range (a wall at 0.9 m read 3x
  too far), and pose drift of the tracker misplaces surfaces. The fill cannot repair wrong geometry.
- 192 px working resolution: texture finer than that does not exist in the pairs. Camera pictures are 640 px wide; nothing finer is used.
- Moving things (people, cars) are drawn from the newest picture only; their backs are never seen.
- The tracker needs steps of a few pixels (about 20+ fps on a bike); the networks run at 0.25-0.4 pictures/s over the quick tunnel today.
- A live fill with 8 diffusion passes costs about 18 GMAC per filled picture (derived); not timed on any phone.
- Licences (5.2, 5.3) can stop a trained network from being shipped if it was trained on non-commercial data.

## 7. Compute

All GMAC are multiply-adds; 1 GMAC = 2 GFLOP. Measured values are from CLAUDE.md or this session.

| per picture | GMAC | source |
|---|---|---|
| depth Small 196 / 266 / 518 | 6.2 / 12.0 / 58 | measured (`nn_run`) |
| depth Base 266 | 43.8 | measured |
| depth Base 518 | about 210 | estimate (Base 266 x the Small ratio 4.85) |
| depth Large 266 | 155 | measured (test only, not offered) |
| segmentation 192x384 | 2.05 | measured |
| segmentation 384x768 | about 8 | estimate (4x the pixels) |
| cleaning v2, one pass, 192 px | about 4.4 | derived |
| U-Net, one pass, 192 px | about 2.2 | derived |
| U-Net fill, 8 passes | about 18 | derived |

**Inference** (sustained TFLOPS = GMAC per picture x 2 x pictures per second / 1000):

| set-up | GMAC per picture | 10 pictures/s | 30 pictures/s |
|---|---|---|---|
| depth 266 + segmentation 384x768 + U-Net fill | about 38 | 0.8 TFLOPS | 2.3 TFLOPS |
| depth Base 518 + segmentation 384x768 + U-Net fill | about 236 | 4.7 TFLOPS | 14 TFLOPS |

Real kernels reach a fraction of a card's peak: plan for **peak = 2-4 x sustained** with good kernels (cuDNN, TensorRT, fp16). Reference
points: the rented Quadro P2000 has about 3 TFLOPS peak fp32; Base 518 depth measured 1.26 s per picture on it, i.e. about 0.34 TFLOPS
effective while training shared the card. A 30 pictures/s Base set-up therefore needs a card in the 40-60 TFLOPS class (a current high-end
consumer or data-centre card); the small set-up at 10 pictures/s fits a mid-range card; a phone is far from either (phone: depth 266 about
4 s, segmentation 384x768 about 13 s per picture, measured earlier).

**Training** (forward + backward is about 3 x the forward):

| | per step (batch 8, 64 x 64 crops) | measured speed | what 100,000 steps costs |
|---|---|---|---|
| cleaning v2 (now) | 25.6 GFLOP (derived) | 275 ms/step = 0.09 TFLOPS effective | 2.6 PFLOP; about 8 hours at today's kernels |
| U-Net | 13 GFLOP (derived, 65.8 k MAC x 32,768 px x 3 x 2) | not measured | 1.3 PFLOP; minutes of arithmetic on a good card, hours at today's speed |

**Decision by Biff (13 Dec 2026): the server has enough compute.** Taken as given. Two consequences stay true: the first limit is
our kernels, not the card (a bigger card helps only as far as the kernels use it), and a model of Reality-View size is still out of
reach on any rented machine, so "enough" means enough for the small generative fill, a teacher run, and larger variants of the U-Net.
It does not change the open questions in section 9, which are about data, licences and the metric.

So the cleaning network's training is limited by **our kernels** (naive, about 3 % of the P2000's peak), not by arithmetic. Better kernels
(cuDNN or tiling) would give 5-20 x. For comparison, a Reality-View-sized generative model is another world: Stable Diffusion v1 (860 M
U-Net) lists **150,000 A100-hours** and a 32 x 8 A100 cluster on its model card (the two figures sit in different sections of the card; read
them separately). At about 100 TFLOPS per A100 sustained at best, that is of the order 10^22 FLOP, 10^7 times our whole cleaning-network run.
**The plan therefore stays small: frozen perception, a small generative fill, a teacher only if it can be licensed.**

Training data volume: pairs are 2.5 KB to 200 KB each; the ring holds 150 MB in the page. A few thousand pairs (1-2 GB on the server) is the
next useful size; the server currently keeps no pairs on disk.

## 8. How it will be tested (proposed limits, to be agreed BEFORE any run)

Per CLAUDE.md: define the metric and the held-out test first. Proposal:

1. **Held-out by place**: at least 3 clips from places never used in training, at least 100 held-out crops, scores on near and far pairs as today.
2. **L1**: cleaned error on hole pixels at most 0.80 x the raw render's (today 0.40 on 20 crops, so the limit is not the hard part).
3. **L2 (leak check)**: error against another picture's truth at least 1.10 x the cleaned error (today 1.9 and 1.35).
4. **Texture (the goal)**: a number that separates texture from blur. The 11 Dec test (colour step between neighbouring cells) was dropped because it did
   not separate the two nets; a replacement is needed: for example, the spread (standard deviation) of the filled pixels against the spread of
   the real pixels in the same region, within 50-150 %, plus a blind side-by-side look by Biff on 30 holes. **Not decided.**
5. **Objects (goal 2)**: held-out **objects** (not clips): fill the revealed side of a car or tree and score it against the real later picture;
   baseline = the plain 2D U-Net without object data. If the object data does not move this number, it did not help.
6. Whatever Biff sees in the picture counts more than the numbers (CLAUDE.md: numbers that pass while the picture is bad are worthless).

## 9. Open decisions for Biff

0. Geometry (4.1b): one depth per pixel (what is built), layered depth, or an object head? A flat-looking car after rotation is only
   fixed by layers or objects; I would add layered depth first.
1. Which source first: own walking pairs mined (5.1), own loops (5.2) or a public dataset (licence check first)?
2. Is a non-commercial teacher (SV3D, Stable Zero123) acceptable if its output only trains a network that stays private?
3. Train the U-Net on the server before any more of the v2 network? (v2 cannot close holes in 3D: no depth output.)
4. A texture metric (point 4 above): which one, and does a blind look decide?
5. Are the real-time targets 10 or 30 pictures per second, and on which hardware (a server card, or the phone)?

## Sources (web search, 13 Dec 2026; summaries only unless noted)

- Depth Anything V2 repository (parameter counts 24.8 M / 97.5 M / 335.3 M; Small Apache-2.0, Base/Large/Giant CC-BY-NC-4.0): https://github.com/DepthAnything/Depth-Anything-V2
- SegFormer paper (B0 about 3.7-3.8 M parameters): https://arxiv.org/abs/2105.15203
- MVImgNet: https://arxiv.org/abs/2303.06042 ; MVImgNet2.0: https://arxiv.org/abs/2412.01430
- CO3D: https://arxiv.org/abs/2109.00512 ; uCO3D: https://arxiv.org/abs/2501.07574 ; Meta page: https://ai.meta.com/datasets/co3d-dataset/
- Objaverse: https://arxiv.org/abs/2212.08051 ; dataset card: https://huggingface.co/datasets/allenai/objaverse ; Objaverse-XL: https://arxiv.org/abs/2307.05663
- SV3D: https://arxiv.org/abs/2403.12008 (licence on the model card https://huggingface.co/stabilityai/sv3d) ; Stable Zero123: https://huggingface.co/stabilityai/stable-zero123 ; TRELLIS: https://github.com/microsoft/TRELLIS
- 3D Photography using Context-aware Layered Depth Inpainting: https://arxiv.org/abs/2004.04727
- LaMa: https://arxiv.org/abs/2109.07161
- Adversarial diffusion distillation: https://arxiv.org/abs/2311.17042 ; Consistency models: https://arxiv.org/abs/2303.01469
- Stable Diffusion v1 model card (training hardware, 150,000 A100-hours in the emissions section): https://huggingface.co/CompVis/stable-diffusion-v-1-3
- Tesla Reality View (secondary press only, no Tesla technical paper; the 1 billion parameter figure and the diffusion description are reported, not confirmed): https://wccftech.com/tesla-is-running-a-1-billion-parameter-ai-model-inside-its-cars-to-generate-real-time-visuals-at-36-fps/ , https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video
