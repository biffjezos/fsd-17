//! birdseye — footage / phone camera → textured 3D room seen from above.
//!
//! JS delivers frames with metric depth from a mono depth network. `sfm` solves
//! the camera poses of a whole video (features, matching, bundle adjustment with
//! the depth as a prior); `map` fuses the depth into a surfel map that `splat`
//! and `layout` turn into flat splats and the room's axes.

pub mod boxes;
pub mod expiry;
pub mod flatten;
pub mod layout;
pub mod map;
pub mod math;
pub mod sfm;
pub mod splat;

use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Engine {
    map: map::SurfelMap,
    tex: Vec<splat::PlaneTex>,
    btex: Vec<splat::PlaneTex>,
    boxes: Vec<boxes::Obox>,
    rest: Vec<f32>,
    /// Surfaces of the last flatten and the gravity direction used for it.
    planes: Vec<([f64; 3], f64)>,
    up: [f64; 3],
    /// Whether two walls meet at a corner (see `flatten::corners_clear`).
    corner: bool,
    /// Real camera frames for texturing the planes (see `add_view`).
    views: Vec<splat::View>,
    /// Camera positions of the fused frames (for hidden-point culling).
    cams: Vec<[f64; 3]>,
    /// Remove points behind walls (off unless asked: it removed too much on some clips).
    cull: bool,
}

#[wasm_bindgen]
impl Engine {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Engine {
        Engine {
            map: map::SurfelMap::new(map::Config::default()),
            tex: vec![],
            rest: vec![],
            planes: vec![],
            up: [0.0, 1.0, 0.0],
            corner: false,
            btex: vec![],
            boxes: vec![],
            views: vec![],
            cams: vec![],
            cull: false,
        }
    }

    /// Tune at runtime: base_voxel, levels, max_depth, max_age, max_radius,
    /// max_surfels, stride, edge_thresh, carve_margin, weight_cap.
    pub fn set_param(&mut self, name: &str, v: f32) -> bool {
        let c = &mut self.map.cfg;
        match name {
            "base_voxel" => c.base_voxel = v.max(0.005),
            "levels" => c.levels = (v as u8).clamp(1, 8),
            "max_depth" => c.max_depth = v,
            "cull" => self.cull = v > 0.5,
            "max_age" => c.max_age = v,
            "max_radius" => c.max_radius = v,
            "max_surfels" => c.max_surfels = v as usize,
            "stride" => c.stride = (v as usize).max(1),
            "phase" => c.phase = v.max(0.0) as usize,
            "edge_thresh" => c.edge_thresh = v,
            "carve_margin" => c.carve_margin = v,
            "weight_cap" => c.weight_cap = v.max(1.0),
            "assoc" => c.assoc = v.max(0.0),
            "layer" => c.layer = v.max(0.0),
            "prune" => c.prune = v > 0.5,
            _ => return false,
        }
        true
    }

    /// RGBA (w×h) → normalized NCHW float tensor (mw×mh) for the depth network
    /// (ImageNet mean/std, bilinear resize).
    pub fn preprocess(&self, rgba: &[u8], w: u32, h: u32, mw: u32, mh: u32) -> Vec<f32> {
        preprocess(rgba, w as usize, h as usize, mw as usize, mh as usize)
    }

    /// Fuse one frame: colour image, metric depth, projection and camera-to-world pose.
    #[allow(clippy::too_many_arguments)]
    pub fn integrate_metric(
        &mut self,
        rgba: &[u8],
        cw: u32,
        ch: u32,
        depth: &[f32],
        dw: u32,
        dh: u32,
        proj: &[f32],
        pose: &[f32],
        time: f32,
    ) {
        self.integrate_inner(
            rgba,
            cw,
            ch,
            depth,
            dw as usize,
            dh as usize,
            proj,
            pose,
            time,
            None,
        );
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.cams.clear();
        self.planes.clear();
    }

    pub fn count(&self) -> u32 {
        self.map.len() as u32
    }
    /// Pointer to count×[x, y, z, radius] f32 in WASM memory.
    pub fn pos_ptr(&self) -> *const f32 {
        self.map.pos.as_ptr()
    }
    /// Pointer to count×[r, g, b, a] u8 in WASM memory.
    pub fn col_ptr(&self) -> *const u8 {
        self.map.col.as_ptr()
    }
    /// count×[nx, ny, nz] f32: surface normal of every surfel ((0,0,0) when unknown).
    pub fn normals(&self) -> Vec<f32> {
        splat::normals(&self.map.pos)
    }
    /// The surfaces the points were flattened onto (exact, grid-aligned, what the points view shows) become the planes
    /// of the plane / splat views; only before the first flatten are they searched for with RANSAC.
    fn scene_planes(&self, nrm: &[f32], max_planes: usize) -> Vec<splat::Plane> {
        let mut found = splat::find_planes(&self.map.pos, nrm, max_planes);
        if self.planes.is_empty() {
            return found;
        }
        // the flattened surfaces first (exact, grid-aligned); a RANSAC plane is kept only if it is not one of them
        let mut out: Vec<splat::Plane> = self
            .planes
            .iter()
            .map(|&(n, o)| splat::Plane {
                n: [n[0] as f32, n[1] as f32, n[2] as f32],
                d: -(o as f32),
                count: 2000,
                u: [0.0; 3],
                v: [0.0; 3],
            })
            .collect();
        found.retain(|r| {
            !out.iter().any(|p| {
                let c: f32 = (0..3).map(|k| p.n[k] * r.n[k]).sum();
                (c.abs() > 0.96 && (c.signum() * r.d - p.d).abs() < 0.25)
                    || c.abs() > 0.99 && (c.signum() * r.d - p.d).abs() < 0.6
            })
        });
        out.extend(found);
        out
    }
    /// Splats for the Gaussian view, 11 floats each (x y z radius, nx ny nz, r g b a): flat surfaces
    /// (ceiling, floor, walls) are found, flattened and merged into big cells; the rest stays as is.
    pub fn splats(&self, max_planes: u32, cell: f32) -> Vec<f32> {
        let nrm = splat::normals(&self.map.pos);
        let mut planes = self.scene_planes(&nrm, max_planes as usize);
        splat::snap_planes(&mut planes, &self.map.pos, self.up);
        splat::planar_splats(
            &self.map.pos,
            &nrm,
            &self.map.col,
            &planes,
            &self.map.classes(),
            cell,
        )
        .all()
    }
    /// Textured planes: finds the flat surfaces and renders each into a texture. Returns how many there are;
    /// read them with `plane_quad` / `plane_rgba`, and the points that are on no plane with `plane_rest`.
    pub fn plane_textures(&mut self, max_planes: u32, cell: f32) -> u32 {
        let nrm = splat::normals(&self.map.pos);
        let mut planes = self.scene_planes(&nrm, max_planes as usize);
        if !self.corner {
            // no clear corner yet: a ceiling plane stays a point cloud (its points fall out of every plane)
            let up = self.up;
            let n = self.map.pos.len() / 4;
            let mut hs: Vec<f64> = (0..n)
                .map(|i| (0..3).map(|k| self.map.pos[i * 4 + k] as f64 * up[k]).sum())
                .collect();
            hs.sort_by(|a, b| a.total_cmp(b));
            let median = hs.get(n / 2).copied().unwrap_or(0.0);
            planes.retain(|p| {
                let nu: f64 = (0..3).map(|k| p.n[k] as f64 * up[k]).sum();
                // plane n·x + d = 0, level: its height along up is -d / (n·up)
                let level = nu.abs() > 0.85;
                !(level && -(p.d as f64) / nu > median)
            });
        }
        splat::snap_planes(&mut planes, &self.map.pos, self.up);
        let sp = splat::planar_splats(
            &self.map.pos,
            &nrm,
            &self.map.col,
            &planes,
            &self.map.classes(),
            cell,
        );
        self.tex = splat::plane_textures(&sp, &planes, cell);
        for t in &mut self.tex {
            splat::texture_from_views(t, cell, &self.views, false);
        }
        self.rest = sp.rest;
        self.tex.len() as u32
    }
    /// Objects as boxes: groups of same-class, non-structural surfels become grid-aligned boxes; every box gets 5 textured
    /// faces (top and 4 sides), painted from the real frames where they saw the face, a darker mean colour elsewhere.
    /// Returns the number of faces; read them with `box_quad` / `box_rgba`. Boxes: `box_info`.
    pub fn box_textures(&mut self, cell: f32) -> u32 {
        let walls: Vec<[f64; 3]> = self.planes.iter().map(|p| p.0).collect();
        let cls = self.map.classes();
        self.boxes = boxes::object_boxes(
            &self.map.pos,
            &self.map.col,
            &cls,
            self.up,
            &walls,
            0.12,
            40,
        );
        // floor height: the lowest level surface found
        let up = self.up;
        let floor_h = self
            .planes
            .iter()
            .filter(|p| (p.0[0] * up[0] + p.0[1] * up[1] + p.0[2] * up[2]).abs() > 0.94)
            .map(|p| {
                let s = (p.0[0] * up[0] + p.0[1] * up[1] + p.0[2] * up[2]).signum();
                p.1 * s
            })
            .min_by(|a, b| a.total_cmp(b));
        boxes::settle(&mut self.boxes, floor_h, 1.2);
        self.btex.clear();
        for b in &self.boxes {
            let p = |a: f64, bb: f64, h: f64| -> [f32; 3] {
                let mut o = [0.0f32; 3];
                for (k, v) in o.iter_mut().enumerate() {
                    *v = (a * b.ax[0][k] + bb * b.ax[1][k] + h * b.ax[2][k]) as f32;
                }
                o
            };
            let (a0, a1, b0, b1, h0, h1) = (b.a[0], b.a[1], b.b[0], b.b[1], b.h[0], b.h[1]);
            let faces = [
                [p(a0, b0, h1), p(a1, b0, h1), p(a1, b1, h1), p(a0, b1, h1)],
                [p(a0, b0, h0), p(a1, b0, h0), p(a1, b0, h1), p(a0, b0, h1)],
                [p(a0, b1, h0), p(a1, b1, h0), p(a1, b1, h1), p(a0, b1, h1)],
                [p(a0, b0, h0), p(a0, b1, h0), p(a0, b1, h1), p(a0, b0, h1)],
                [p(a1, b0, h0), p(a1, b1, h0), p(a1, b1, h1), p(a1, b0, h1)],
            ];
            for f in faces {
                let len = |x: [f32; 3], y: [f32; 3]| {
                    ((x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2) + (x[2] - y[2]).powi(2)).sqrt()
                };
                let w = ((len(f[0], f[1]) / cell).ceil() as usize).clamp(1, 120);
                let h = ((len(f[0], f[3]) / cell).ceil() as usize).clamp(1, 120);
                let mut rgba = vec![0u8; w * h * 4];
                for px in rgba.chunks_mut(4) {
                    px[0] = (b.col[0] as f32 * 0.8) as u8;
                    px[1] = (b.col[1] as f32 * 0.8) as u8;
                    px[2] = (b.col[2] as f32 * 0.8) as u8;
                    px[3] = 255;
                }
                let mut corners = [0.0f32; 12];
                for (j, c) in f.iter().enumerate() {
                    corners[j * 3..j * 3 + 3].copy_from_slice(c);
                }
                let mut t = splat::PlaneTex {
                    corners,
                    w,
                    h,
                    rgba,
                };
                splat::texture_from_views(&mut t, cell, &self.views, true);
                self.btex.push(t);
            }
        }
        self.btex.len() as u32
    }
    pub fn box_quad(&self, i: u32) -> Vec<f32> {
        let t = &self.btex[i as usize];
        let mut v = t.corners.to_vec();
        v.push(t.w as f32);
        v.push(t.h as f32);
        v
    }
    pub fn box_rgba(&self, i: u32) -> Vec<u8> {
        self.btex[i as usize].rgba.clone()
    }
    /// Number of boxes and their class ids.
    pub fn box_classes(&self) -> Vec<u8> {
        self.boxes.iter().map(|b| b.cls).collect()
    }
    /// 4 corners (12 floats) then width and height in texels of plane `i`'s texture.
    pub fn plane_quad(&self, i: u32) -> Vec<f32> {
        let t = &self.tex[i as usize];
        let mut v = t.corners.to_vec();
        v.push(t.w as f32);
        v.push(t.h as f32);
        v
    }
    pub fn plane_rgba(&self, i: u32) -> Vec<u8> {
        self.tex[i as usize].rgba.clone()
    }
    /// Splats (11 floats each) of the points that lie on no plane.
    pub fn plane_rest(&self) -> Vec<f32> {
        self.rest.clone()
    }
    /// Flatten walls, floor and ceiling in place: points that form several thin sheets are moved onto one
    /// plane per surface. `reach` (metres) is how far from a plane's centre a point is still pulled in.
    /// Returns [directions, surfaces, snapped points, points].
    pub fn flatten(&mut self, reach: f32, ux: f32, uy: f32, uz: f32) -> Vec<u32> {
        let wt = self.map.weights();
        let cls = self.map.classes();
        self.up = [ux as f64, uy as f64, uz as f64];
        let s = flatten::flatten(
            &mut self.map.pos,
            &self.map.col,
            &wt,
            &cls,
            reach as f64,
            [ux as f64, uy as f64, uz as f64],
        );
        self.planes = s.planes.clone();
        self.corner = flatten::corners_clear(&self.planes, self.up);
        let hidden = if self.cull { self.cull_hidden() } else { 0 };
        vec![
            s.directions as u32,
            s.surfaces as u32,
            s.snapped as u32,
            s.points as u32,
            hidden as u32,
        ]
    }
    /// Remove points that lie behind a wall / floor / ceiling: every camera is on one side of such a surface, so
    /// whatever is on the other side (within the surface's extent) cannot have been seen and is a depth error.
    /// Surfaces with windows or doors in them are skipped (the view through them is real).
    pub fn cull_hidden(&mut self) -> usize {
        let n = self.map.len();
        if self.cams.is_empty() || self.planes.is_empty() || n == 0 {
            return 0;
        }
        let cls = self.map.classes();
        let mut kill = vec![false; n];
        for &(nm, d) in &self.planes {
            let side = |p: [f64; 3]| nm[0] * p[0] + nm[1] * p[1] + nm[2] * p[2] + d;
            let pos_c = self.cams.iter().filter(|&&c| side(c) > 0.05).count();
            let neg_c = self.cams.iter().filter(|&&c| side(c) < -0.05).count();
            if pos_c.min(neg_c) * 20 > self.cams.len() || pos_c + neg_c == 0 {
                continue; // cameras on both sides: nothing is "behind"
            }
            let sign = if pos_c >= neg_c { 1.0 } else { -1.0 };
            let a = if nm[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let u = {
                let c = [
                    nm[1] * a[2] - nm[2] * a[1],
                    nm[2] * a[0] - nm[0] * a[2],
                    nm[0] * a[1] - nm[1] * a[0],
                ];
                let l = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt().max(1e-12);
                [c[0] / l, c[1] / l, c[2] / l]
            };
            let v = [
                nm[1] * u[2] - nm[2] * u[1],
                nm[2] * u[0] - nm[0] * u[2],
                nm[0] * u[1] - nm[1] * u[0],
            ];
            let at = |i: usize| {
                let q = &self.map.pos[i * 4..i * 4 + 3];
                [q[0] as f64, q[1] as f64, q[2] as f64]
            };
            let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
            let (mut inl, mut see_through) = (0usize, 0usize);
            for (i, &c) in cls.iter().enumerate() {
                let p = at(i);
                if side(p).abs() < 0.06 {
                    inl += 1;
                    if c == 8 || c == 14 {
                        see_through += 1;
                    }
                    let (x, y) = (
                        u[0] * p[0] + u[1] * p[1] + u[2] * p[2],
                        v[0] * p[0] + v[1] * p[1] + v[2] * p[2],
                    );
                    x0 = x0.min(x);
                    x1 = x1.max(x);
                    y0 = y0.min(y);
                    y1 = y1.max(y);
                }
            }
            if inl < 150 || see_through * 12 > inl {
                continue;
            }
            for (i, k) in kill.iter_mut().enumerate() {
                let p = at(i);
                if side(p) * sign < -0.12 {
                    let (x, y) = (
                        u[0] * p[0] + u[1] * p[1] + u[2] * p[2],
                        v[0] * p[0] + v[1] * p[1] + v[2] * p[2],
                    );
                    if x >= x0 && x <= x1 && y >= y0 && y <= y1 {
                        *k = true;
                    }
                }
            }
        }
        self.map.remove_flagged(&kill)
    }
    /// Forget the camera frames kept for texturing.
    pub fn clear_views(&mut self) {
        self.views.clear();
    }
    /// Keep one real camera frame (colour `rgba` w×h, its metric `depth` dw×dh in scene scale, projection and pose) so that
    /// `plane_textures` can paint the flat surfaces with real pixels instead of the fused surfel colours.
    #[allow(clippy::too_many_arguments)]
    pub fn add_view(
        &mut self,
        rgba: &[u8],
        w: u32,
        h: u32,
        depth: &[f32],
        labels: &[u8],
        dw: u32,
        dh: u32,
        proj: &[f32],
        pose: &[f32],
    ) {
        if rgba.len() != (w * h * 4) as usize || depth.len() != (dw * dh) as usize {
            return;
        }
        self.views.push(splat::View {
            rgba: rgba.to_vec(),
            w: w as usize,
            h: h as usize,
            depth: depth.to_vec(),
            labels: if labels.len() == depth.len() {
                labels.to_vec()
            } else {
                vec![]
            },
            dw: dw as usize,
            dh: dh as usize,
            intr: math::Intr::from_proj(&math::to_m4(proj)),
            cam_to_world: math::to_m4(pose),
        });
    }
    /// Gravity as the flattened surfaces see it (3 floats), empty if there is no level surface yet.
    pub fn refined_up(&self) -> Vec<f32> {
        flatten::level_up(&self.planes, self.up)
            .map(|v| vec![v[0] as f32, v[1] as f32, v[2] as f32])
            .unwrap_or_default()
    }
    /// True when two walls meet at a clear corner (the ceiling is only built then).
    pub fn corners_clear(&self) -> bool {
        self.corner
    }
    /// Like `integrate_metric`, with a semantic class (ADE20K id, 255 = unknown) for every depth pixel.
    #[allow(clippy::too_many_arguments)]
    pub fn integrate_labeled(
        &mut self,
        rgba: &[u8],
        cw: u32,
        ch: u32,
        depth: &[f32],
        labels: &[u8],
        dw: u32,
        dh: u32,
        proj: &[f32],
        pose: &[f32],
        time: f32,
    ) {
        let ok = labels.len() == (dw * dh) as usize;
        self.integrate_inner(
            rgba,
            cw,
            ch,
            depth,
            dw as usize,
            dh as usize,
            proj,
            pose,
            time,
            ok.then_some(labels),
        );
    }
    /// Semantic class of each surfel (255 = unknown).
    pub fn classes(&self) -> Vec<u8> {
        self.map.classes()
    }
    /// Depth of one frame with wall / floor / ceiling pixels moved onto the surfaces found by the last `flatten`
    /// (second pass). `labels` are ADE20K classes per depth pixel; unchanged where nothing fits.
    #[allow(clippy::too_many_arguments)]
    pub fn refine_depth(
        &self,
        depth: &[f32],
        labels: &[u8],
        dw: u32,
        dh: u32,
        proj: &[f32],
        pose: &[f32],
    ) -> Vec<f32> {
        flatten::refine_depth(
            depth,
            labels,
            dw as usize,
            dh as usize,
            &math::Intr::from_proj(&math::to_m4(proj)),
            &math::to_m4(pose),
            &self.planes,
            self.up,
        )
    }
    /// How often each surfel was observed.
    pub fn weights(&self) -> Vec<f32> {
        self.map.weights()
    }
}

impl Engine {
    #[allow(clippy::too_many_arguments)]
    fn integrate_inner(
        &mut self,
        rgba: &[u8],
        cw: u32,
        ch: u32,
        depth: &[f32],
        dw: usize,
        dh: usize,
        proj: &[f32],
        pose: &[f32],
        time: f32,
        labels: Option<&[u8]>,
    ) {
        let f = map::Frame {
            rgba,
            cw: cw as usize,
            ch: ch as usize,
            depth,
            dw,
            dh,
            proj: math::to_m4(proj),
            cam_to_world: math::to_m4(pose),
            time,
            labels,
        };
        if pose.len() >= 15 {
            self.cams
                .push([pose[12] as f64, pose[13] as f64, pose[14] as f64]);
        }
        self.map.integrate(&f);
    }
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

pub fn preprocess(rgba: &[u8], w: usize, h: usize, mw: usize, mh: usize) -> Vec<f32> {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    let plane = mw * mh;
    let mut out = vec![0f32; plane * 3];
    for y in 0..mh {
        let sy = ((y as f32 + 0.5) * h as f32 / mh as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let (y0, fy) = (sy as usize, sy.fract());
        let y1 = (y0 + 1).min(h - 1);
        for x in 0..mw {
            let sx = ((x as f32 + 0.5) * w as f32 / mw as f32 - 0.5).clamp(0.0, (w - 1) as f32);
            let (x0, fx) = (sx as usize, sx.fract());
            let x1 = (x0 + 1).min(w - 1);
            for c in 0..3 {
                let p = |xx: usize, yy: usize| rgba[(yy * w + xx) * 4 + c] as f32;
                let v = (p(x0, y0) * (1.0 - fx) + p(x1, y0) * fx) * (1.0 - fy)
                    + (p(x0, y1) * (1.0 - fx) + p(x1, y1) * fx) * fy;
                out[c * plane + y * mw + x] = (v / 255.0 - MEAN[c]) / STD[c];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_unproject_roundtrip() {
        let p = math::perspective(1.0, 0.75, 0.1, 100.0);
        let i = math::Intr::from_proj(&p);
        let pc = i.unproject(0.3, 0.8, 4.0);
        let (u, v, d) = i.project(pc).unwrap();
        assert!((u - 0.3).abs() < 1e-5 && (v - 0.8).abs() < 1e-5 && (d - 4.0).abs() < 1e-4);
    }
}

/// Frames used by the field-of-view search (see `Reconstruction::estimate_fov`).
const FOV_SEARCH_FRAMES: usize = 30;

/// Offline reconstruction of a whole video: add keyframes (image + depth), `solve`, read the poses.
#[wasm_bindgen]
pub struct Reconstruction {
    s: sfm::Sfm,
}

#[wasm_bindgen]
impl Reconstruction {
    #[wasm_bindgen(constructor)]
    pub fn new(fov_y: f64) -> Reconstruction {
        Reconstruction {
            s: sfm::Sfm::new(fov_y),
        }
    }

    /// The camera's field of view is not known for a video or a phone: try each candidate (vertical, radians), solve, and keep the
    /// one that places the most frames with the smallest reprojection error. Returns the chosen vertical fov (left set).
    pub fn estimate_fov(&mut self, cands: Vec<f64>) -> f64 {
        // Every candidate is a full solve, and the field of view is a property of the camera: the first block of contiguous
        // frames is enough (keeps the overlap between neighbours, and keeps the page responsive on long sessions).
        let rest = self
            .s
            .frames
            .split_off(self.s.frames.len().min(FOV_SEARCH_FRAMES));
        let r = self.estimate_fov_on_held_frames(cands);
        self.s.frames.extend(rest);
        self.s.poses.clear();
        self.s.edges.clear();
        self.s.err.clear();
        r
    }

    fn estimate_fov_on_held_frames(&mut self, cands: Vec<f64>) -> f64 {
        let mut best = (f64::MIN, self.s.fov_y);
        for fov in cands {
            self.s.fov_y = fov;
            let placed = self.s.solve();
            if placed < 2 {
                continue;
            }
            let errs: Vec<f64> = self
                .s
                .err
                .iter()
                .zip(&self.s.poses)
                .filter(|(_, p)| p.is_some())
                .map(|(e, _)| *e)
                .collect();
            let mean = errs.iter().sum::<f64>() / errs.len().max(1) as f64;
            let score = placed as f64 * 10.0 - mean;
            if score > best.0 {
                best = (score, fov);
            }
        }
        self.s.fov_y = best.1;
        best.1
    }

    /// Add a keyframe. Features are found in `feat_rgba` (a larger copy of the frame, fw×fh);
    /// `depth` (dw×dh, metric) is sampled at their positions. Returns the frame count.
    pub fn add_frame(
        &mut self,
        feat_rgba: &[u8],
        fw: u32,
        fh: u32,
        depth: &[f32],
        dw: u32,
        dh: u32,
    ) -> u32 {
        let (w, h) = (fw as usize, fh as usize);
        let gray: Vec<u8> = feat_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .take(w * h)
            .map(|p| ((299 * p[0] as u32 + 587 * p[1] as u32 + 114 * p[2] as u32) / 1000) as u8)
            .collect();
        let fr = sfm::Frame::from_image(&gray, w, h, depth, dw as usize, dh as usize, 1200);
        self.s.frames.push(fr);
        self.s.frames.len() as u32
    }

    /// Match, verify, chain and bundle-adjust. Returns how many frames got a pose.
    pub fn solve(&mut self) -> u32 {
        self.s.solve() as u32
    }

    pub fn log(&self) -> String {
        self.s.log.clone()
    }

    /// Camera-to-world pose of frame `i` (16 floats, app convention), empty if not registered.
    pub fn pose(&self, i: u32) -> Vec<f32> {
        self.s
            .pose_gl(i as usize)
            .map(|p| p.0.to_vec())
            .unwrap_or_default()
    }

    /// Mean reprojection error of frame `i` in pixels (at 640 px height): lower is more trustworthy.
    pub fn error(&self, i: u32) -> f32 {
        self.s.err.get(i as usize).copied().unwrap_or(0.0) as f32
    }

    /// Developer knob: pixels (at 640 px height) of mean match disagreement above which a solved frame is dropped.
    pub fn set_quarantine(&mut self, px: f64) {
        self.s.quarantine_px = px;
    }

    /// The phone's gyro orientation of frame `i` (camera-to-world, 16 floats, app convention). Used only to bridge adjacent
    /// frames whose features do not connect (rotation only).
    pub fn set_gyro(&mut self, i: u32, m: &[f32]) {
        if m.len() < 16 || i as usize >= self.s.frames.len() {
            return;
        }
        // app convention (y up, looks −z) → CV (y down, looks +z): flip y and z on both sides
        let f = [1.0, -1.0, -1.0];
        let mut r = [[0.0f64; 3]; 3];
        for (row, rr) in r.iter_mut().enumerate() {
            for (c, v) in rr.iter_mut().enumerate() {
                *v = f[row] * f[c] * m[4 * c + row] as f64;
            }
        }
        self.s.frames[i as usize].gyro = Some(r);
    }

    /// Which frames to forget (1 = keep): too old (`max_age` s before the newest), too far (`max_radius` m from the newest placed
    /// camera, using the poses of the last solve) or beyond `max_frames` (oldest first). `times` = capture time of every frame.
    pub fn expire_mask(
        &self,
        times: &[f64],
        max_age: f64,
        max_radius: f64,
        max_frames: u32,
    ) -> Vec<u8> {
        let pos: Vec<Option<[f64; 3]>> = (0..self.s.frames.len())
            .map(|i| self.s.poses.get(i).and_then(|p| p.as_ref()).map(|p| p.p))
            .collect();
        let lim = expiry::Limits {
            max_age,
            max_radius,
            max_frames: max_frames as usize,
        };
        expiry::keep_mask(&pos, times, &lim)
            .into_iter()
            .map(u8::from)
            .collect()
    }

    /// Forget the frames whose mask entry is 0 (poses are invalid until the next `solve`). Returns the frames left.
    pub fn retain(&mut self, keep: &[u8]) -> u32 {
        self.s
            .retain(&keep.iter().map(|k| *k != 0).collect::<Vec<_>>());
        self.s.frames.len() as u32
    }

    /// Factor that turns frame `i`'s depth map into metres in the solved scene.
    pub fn scale(&self, i: u32) -> f32 {
        self.s.pose_gl(i as usize).map(|p| p.1).unwrap_or(1.0)
    }
}

/// Keyframe selection by shared features (what SLAM systems do): every candidate frame gets ORB features, and a new keyframe is
/// due when the last keyframe's features are no longer matched well in the candidate. Blurry or plain frames find few features,
/// so they are skipped without any separate blur test.
#[wasm_bindgen]
pub struct Scanner {
    feats: Vec<Vec<[u64; 4]>>,
}

#[wasm_bindgen]
impl Scanner {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Scanner {
        Scanner { feats: vec![] }
    }
    /// Find the features of a frame (w×h rgba); returns its id.
    pub fn add(&mut self, rgba: &[u8], w: u32, h: u32) -> u32 {
        let (w, h) = (w as usize, h as usize);
        let gray: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .take(w * h)
            .map(|p| ((299 * p[0] as u32 + 587 * p[1] as u32 + 114 * p[2] as u32) / 1000) as u8)
            .collect();
        let f = sfm::orb::extract(&gray, w, h, 800);
        self.feats.push(f.desc);
        (self.feats.len() - 1) as u32
    }
    pub fn count(&self, i: u32) -> u32 {
        self.feats.get(i as usize).map_or(0, |f| f.len() as u32)
    }
    /// How many features of frame `i` are matched (ratio test + cross-check) in frame `j`.
    pub fn matches(&self, i: u32, j: u32) -> u32 {
        match (self.feats.get(i as usize), self.feats.get(j as usize)) {
            (Some(a), Some(b)) if !a.is_empty() && !b.is_empty() => {
                sfm::orb::match_features(a, b, 0.8).len() as u32
            }
            _ => 0,
        }
    }
    /// Free the features of a frame that is no longer needed.
    pub fn release(&mut self, i: u32) {
        if let Some(f) = self.feats.get_mut(i as usize) {
            *f = vec![];
        }
    }
}

impl Default for Scanner {
    fn default() -> Self {
        Self::new()
    }
}
