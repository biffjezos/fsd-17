# Plan: structure first, then objects as boxes, then detail

Why: the views (planes / mesh / points / splats) were built from different data and post-processing, so they disagree, and
adding fixes one view at a time made results drift ("it was better before"). This plan makes ONE scene model that every
view renders from, and fixes the order of work so each stage can be checked on its own.

## What the literature says (searched Dec 2026)
- **Layout + objects together is a known formulation.** Monocular object-and-plane SLAM (arXiv 1809.03415) represents the world as
  cuboid objects plus layout planes (wall, floor) and refines both with the camera poses. Cuboids come from a 2D detection plus
  vanishing points (CubeSLAM, arXiv 1806.00557) and are scored by edge alignment. We already have gravity and the wall axes, which
  replace vanishing points: boxes only need yaw from the room grid.
- **Parametric room models are the product norm.** Apple RoomPlan outputs separate walls / doors / windows / floors / objects
  (couch, table, cabinet ...) as parametric items, not one mesh. Walls and openings are found as lines and lifted using wall height.
- **Planes are best found in 3D over a fragment sequence and fused, not per frame** (PlanarRecon CVPR 2022, UniPlane 2024). Errors
  concentrate on small planar regions and edges: do not expect small planes to be reliable.
- **Scale drift in monocular depth is the main source of inconsistent geometry** (arXiv 2308.05733: optimise a few parameters per
  frame before fusing; VFM-Recon 2603.12657: align scale from pairwise consistency; 2605.25308: drift is mostly scale/shift, not
  per-frame noise). We tried a per-frame depth offset in BA and it gave only 4 % lower cost, but a per-frame *scale* is already in
  the BA; a per-frame **shift** fitted against the found planes (floor, walls) is the cheap next experiment.
- Semantic segmentation (ADE20K) is semantic, not instance: two chairs side by side merge. Boxes per connected component are a
  heuristic; Cube R-CNN / Omni3D (arXiv 2207.10660) does single-image 3D boxes but is too heavy for a phone browser.

## Stages (each is shown, checked on the hotel clip and the owner's clip before the next starts)
0. **Structure only.** Floor = level plane on the grid; walls = vertical planes square to each other, standing on the floor
   (one edge on it); ceiling only after a corner. Rectangles, alpha where unseen. Objects are left out entirely (like a person
   walking in who ignores the clutter). [done: planes view]
1. **Objects as boxes, untextured.** Same-class non-structural surfels grouped in 3D, grid-aligned box, >= 6 cm thick.
   [prototype done: Show = boxes; see below for what is wrong with it]
2. **Support relations.** A box rests on the floor or on another box (laptop on table): snap box bottoms to the top of what is
   below, remove floating boxes, merge fragments (bed = one box, not 3).
3. **Real pixels on every face** from the frames that see it unobstructed (same `texture_from_views` as walls); unseen faces get
   a darker mean colour or alpha.
4. **One renderer for all views.** Mesh view = structure + boxes (no raw per-frame depth); points/splats stay as raw views.
5. **Re-run the footage for detail**: inside and around boxes only, with depth detail where the box says the surface is not flat.
6. Depth consistency: per-frame shift against floor/walls before fusing.

## Known problems of the stage-1 prototype (hotel clip)
- Boxes are dark (mean colour x 0.55) and look untextured: real-pixel painting needs the face to match the frame depth within
  0.2 m + 9 %, and a bounding box is often further from the visible skin than that.
- The floor plane shows as grey with white patches: its real-pixel texture is missing in this view.
- ADE classes group by label only: a table and the TV stand of the same class would merge if they touch.
- Box height of a table seen only from above starts at the visible top and grows down 6 cm; it should extend to the floor.
