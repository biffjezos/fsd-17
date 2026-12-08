# Footage → room: what the steps are, and what we build

## Why the point cloud alone is not enough
Every product that gets a clean room (Apple RoomPlan, Matterport, Polycam, RealityScan) does **not** show
the raw depth points. They do four separate things:

1. **Camera poses for all frames, solved together** (feature matching across the whole video, then bundle
   adjustment). A frame-to-frame tracker drifts; a global solve closes the loop when you come back to the
   same wall. RealityScan's alignment step and COLMAP are exactly this.
2. **Depth/points placed with those poses.**
3. **Structure fitting**: find the big planes, snap them to the room's two or three dominant directions
   (Manhattan world: walls meet at 90°), merge duplicates, cut each plane to a rectangle. RoomPlan outputs
   walls, windows, doors and openings as *parametric* rectangles, not points.
4. **Texture / detail** on top: a coarse model first, refined where more pixels exist.

Our current app does 2 and a weak version of 1, then draws points. The doubled walls come from step 1
(drift), and the lumpy ceiling from skipping step 3.

## What we build, in order
| # | Step | State |
|---|------|-------|
| A | Room layout from the map: planes → dominant axes → merge parallel duplicates → rectangles | done: `src/layout.rs` (Show: room) |
| B | Global camera poses: features, matching across the video, RANSAC, loop candidates, bundle adjustment with depth priors, written in Rust | done: `src/sfm` (no focal refinement yet; blurry stretches stay unconnected) |
| C | Windows/doors: rectangles on a wall plane where the picture is much darker/brighter than the wall | planned |
| D | Texture each rectangle from the frames that see it best; refine detail where plane fit is poor | planned |
| E | Moving objects: reject features whose epipolar error is high after the global solve; only static structure is fitted | planned |

## Why step A first
It is a post-process on the point cloud we already make, so it can be checked on the real video now.
Duplicated walls from drift fall onto the same axis-aligned plane and merge, which hides part of the drift
until step B removes it.

## Sources
- RoomPlan (parametric walls/windows/doors/openings, ARKit + LiDAR): https://developer.apple.com/wwdc22/10127
- Layout from multi-view images with a Manhattan assumption (PixCuboid): https://arxiv.org/html/2508.04659v1
- Plane-DUSt3R (structural planes from unposed views): https://arxiv.org/html/2502.16779v2
- RealityScan 2.0 (alignment is the base of everything else): https://dev.epicgames.com/documentation/realityscan/realityscan-2-1
