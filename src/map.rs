//! Voxel-hashed surfel map.
//!
//! * Each surfel = position + splat radius + colour (+ bookkeeping).
//! * Keys are multi-resolution: a point observed from far away (large pixel
//!   footprint) lands in a coarser voxel, so distant geometry costs few surfels.
//! * Splat radius ≈ pixel footprint, so neighbouring splats overlap and the
//!   renderer fills gaps without needing a point per real-world pixel.
//! * Forgetting: too old (not re-observed), too far from the camera, or seen
//!   to be in free space (something used to be there, now we see through it).
//!
//! Storage is struct-of-arrays and kept compact with swap_remove, so the JS
//! renderer can read `pos` / `col` straight out of WASM memory (zero copy).

use crate::math::*;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Config {
    /// Finest voxel edge (m).
    pub base_voxel: f32,
    /// Number of resolution levels (each doubles the voxel size).
    pub levels: u8,
    /// Ignore depth beyond this (m).
    pub max_depth: f32,
    /// Forget surfels not re-observed for this long (s).
    pub max_age: f32,
    /// Forget surfels further than this from the camera (m).
    pub max_radius: f32,
    /// Hard memory cap.
    pub max_surfels: usize,
    /// Use every n-th depth pixel.
    pub stride: usize,
    /// Shifts the sampling grid so successive frames fill in the pixels earlier ones skipped.
    pub phase: usize,
    /// Relative depth jump that marks an occlusion edge (flying pixels are dropped).
    pub edge_thresh: f32,
    /// Relative margin for free-space carving.
    pub carve_margin: f32,
    /// Running-average weight cap (higher = steadier, slower to adapt).
    pub weight_cap: f32,
    /// Projective association tolerance (relative depth). A new depth sample that lands
    /// within this of an existing surfel along the same pixel ray updates that surfel
    /// (running average) instead of creating a second one. 0 = off (voxel merge only).
    pub assoc: f32,
    /// Layer merging (relative depth, 0 = off): a sample that lands on the nearest surfel of its pixel ray but is
    /// further apart than `assoc` still joins it when the colours agree (a camera sees one surface per ray, so two
    /// same-coloured layers on one ray are one wall with wrong depth). The better-observed surfel wins.
    pub layer: f32,
    /// Forget stale / far / seen-through surfels on each frame. Progressive passes of one
    /// frame switch this off after the first so a frame cannot carve three times.
    pub prune: bool,
    /// Weight samples by quality (near, from a frame that matched the map) and let a clearly
    /// better sample override a weak surfel instead of being averaged into it.
    pub quality: bool,
    /// How well the current frame stitched onto the map, 0..1 (set per frame).
    pub frame_q: f32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            base_voxel: 0.03,
            levels: 5,
            max_depth: 12.0,
            max_age: 90.0,
            max_radius: 30.0,
            max_surfels: 400_000,
            stride: 2,
            phase: 0,
            edge_thresh: 0.08,
            carve_margin: 0.12,
            weight_cap: 12.0,
            assoc: 0.0,
            layer: 0.0,
            prune: true,
            quality: false,
            frame_q: 1.0,
        }
    }
}

#[derive(Clone, Copy, Hash, PartialEq, Eq, Debug)]
struct Key {
    l: u8,
    x: i32,
    y: i32,
    z: i32,
}

#[derive(Clone, Copy, Debug)]
struct Meta {
    key: Key,
    w: f32,
    conf: f32,
    last_seen: f32,
    rgb: [f32; 3],
    /// Frame counter value of the last projective update (a surfel is averaged once per frame).
    upd: u32,
    /// Best sample quality merged in so far.
    q: f32,
    /// Semantic class (ADE20K id, `NO_CLASS` = unknown) by Boyer-Moore majority vote over the frames that saw it.
    cls: u8,
    cls_n: u8,
}

/// Class of a surfel that no segmentation has labelled.
pub const NO_CLASS: u8 = 255;

impl Meta {
    fn vote(&mut self, c: u8) {
        if c == NO_CLASS {
            return;
        }
        if self.cls == c {
            self.cls_n = self.cls_n.saturating_add(1).min(20);
        } else if self.cls_n == 0 {
            self.cls = c;
            self.cls_n = 1;
        } else {
            self.cls_n -= 1;
        }
    }
}

pub struct Frame<'a> {
    pub rgba: &'a [u8],
    pub cw: usize,
    pub ch: usize,
    /// Metric depth, dw×dh, 0 = invalid.
    pub depth: &'a [f32],
    pub dw: usize,
    pub dh: usize,
    pub proj: M4,
    pub cam_to_world: M4,
    pub time: f32,
    /// Optional semantic class per depth pixel (dw×dh, ADE20K ids).
    pub labels: Option<&'a [u8]>,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    pub seethru: u32,
    pub visible: u32,
    pub added: u32,
    pub fused: u32,
    pub carved: u32,
    pub aged: u32,
    pub far: u32,
}

pub struct SurfelMap {
    pub cfg: Config,
    index: HashMap<Key, u32>,
    /// x, y, z, radius per surfel.
    pub pos: Vec<f32>,
    /// r, g, b, a per surfel.
    pub col: Vec<u8>,
    meta: Vec<Meta>,
    frame_no: u32,
    pub last: Stats,
}

impl SurfelMap {
    pub fn new(cfg: Config) -> Self {
        SurfelMap {
            cfg,
            index: HashMap::new(),
            pos: Vec::new(),
            col: Vec::new(),
            meta: Vec::new(),
            frame_no: 0,
            last: Stats::default(),
        }
    }

    pub fn len(&self) -> usize {
        self.meta.len()
    }

    pub fn is_empty(&self) -> bool {
        self.meta.is_empty()
    }

    /// Voxel level used for a pixel footprint (same rule as integration).
    pub fn level_for(&self, footprint: f32) -> u8 {
        let max_l = self.cfg.levels.saturating_sub(1);
        ((footprint / self.cfg.base_voxel).log2().ceil().max(0.0) as u8).min(max_l)
    }

    /// Nearest stored surfel to `p` among the 27 voxels around it at `level`.
    pub fn nearest(&self, p: V3, level: u8) -> Option<(V3, f32)> {
        let vs = self.cfg.base_voxel * (1u32 << level) as f32;
        let c = [
            (p[0] / vs).floor() as i32,
            (p[1] / vs).floor() as i32,
            (p[2] / vs).floor() as i32,
        ];
        let mut best: Option<(V3, f32)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let key = Key {
                        l: level,
                        x: c[0] + dx,
                        y: c[1] + dy,
                        z: c[2] + dz,
                    };
                    if let Some(&i) = self.index.get(&key) {
                        let i = i as usize;
                        let q = [self.pos[i * 4], self.pos[i * 4 + 1], self.pos[i * 4 + 2]];
                        let d = len(sub(q, p));
                        if best.is_none_or(|b| d < b.1) {
                            best = Some((q, d));
                        }
                    }
                }
            }
        }
        best
    }

    /// Quality of one depth sample: near beats far, scaled by how well its frame stitched.
    fn sample_quality(&self, d: f32) -> f32 {
        if self.cfg.quality {
            (self.cfg.frame_q / (1.0 + (d / 4.0).powi(2))).clamp(0.05, 1.0)
        } else {
            1.0
        }
    }

    /// Blend factor and new (weight, quality) for merging a sample of quality `qs` into a surfel.
    fn blend(&self, w: f32, q: f32, qs: f32, cap: f32) -> (f32, f32, f32) {
        let wn = if self.cfg.quality { qs } else { 1.0 };
        let mut k = wn / (w + wn);
        if self.cfg.quality && qs > 1.5 * q {
            k = k.max(0.5); // clearly better than anything merged so far: mostly replace
        }
        (k, (w + wn).min(cap), q.max(qs))
    }

    /// Draw the map into a view: nearest surfel depth and surfel id per pixel
    /// (`u32::MAX` / 0 where nothing is there). Used for projective association
    /// and for aligning a new depth map to what is already known.
    pub fn render(&self, cam: &M4, intr: &Intr, w: usize, h: usize) -> (Vec<f32>, Vec<u32>) {
        let mut zb = vec![0f32; w * h];
        let mut ib = vec![u32::MAX; w * h];
        let focal = intr.p0.abs() * w as f32 * 0.5;
        for i in 0..self.meta.len() {
            let p = [self.pos[i * 4], self.pos[i * 4 + 1], self.pos[i * 4 + 2]];
            let Some((u, v, d)) = intr.project(inv_xform_point(cam, p)) else {
                continue;
            };
            if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
                continue;
            }
            let r = (self.pos[i * 4 + 3] * focal / d).clamp(0.6, 4.0);
            let (cx, cy) = (u * w as f32, v * h as f32);
            let x0 = (cx - r).floor().max(0.0) as usize;
            let x1 = ((cx + r).ceil() as usize).min(w);
            let y0 = (cy - r).floor().max(0.0) as usize;
            let y1 = ((cy + r).ceil() as usize).min(h);
            for y in y0..y1 {
                for x in x0..x1 {
                    let k = y * w + x;
                    if zb[k] == 0.0 || d < zb[k] {
                        zb[k] = d;
                        ib[k] = i as u32;
                    }
                }
            }
        }
        (zb, ib)
    }

    /// How often each surfel has been observed (running-average weight, capped).
    pub fn weights(&self) -> Vec<f32> {
        self.meta.iter().map(|m| m.w).collect()
    }

    /// Semantic class of every surfel (`NO_CLASS` where unlabelled).
    pub fn classes(&self) -> Vec<u8> {
        self.meta.iter().map(|m| m.cls).collect()
    }

    pub fn clear(&mut self) {
        self.index.clear();
        self.pos.clear();
        self.col.clear();
        self.meta.clear();
    }

    fn remove(&mut self, i: usize) {
        let key = self.meta[i].key;
        self.index.remove(&key);
        let last = self.meta.len() - 1;
        self.meta.swap_remove(i);
        for k in 0..4 {
            self.pos.swap(i * 4 + k, last * 4 + k);
            self.col.swap(i * 4 + k, last * 4 + k);
        }
        self.pos.truncate(last * 4);
        self.col.truncate(last * 4);
        if i < last {
            let moved = self.meta[i].key;
            self.index.insert(moved, i as u32);
        }
    }

    /// Occlusion-edge mask. A plane is *linear* in inverse depth across the
    /// image, so slanted floors/walls have ~zero second difference of 1/z,
    /// while depth discontinuities (and the flying pixels around them) spike.
    fn edge_mask(&self, depth: &[f32], w: usize, h: usize) -> Vec<bool> {
        let thr = self.cfg.edge_thresh;
        let inv = |x: usize, y: usize| {
            let d = depth[y * w + x];
            if d > 0.0 {
                1.0 / d
            } else {
                0.0
            }
        };
        let mut m = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let c = inv(x, y);
                if c <= 0.0 {
                    m[y * w + x] = true;
                    continue;
                }
                let mut bad = false;
                if x > 0 && x + 1 < w {
                    let (l, r) = (inv(x - 1, y), inv(x + 1, y));
                    bad |= l <= 0.0 || r <= 0.0 || (l + r - 2.0 * c).abs() > thr * c;
                }
                if y > 0 && y + 1 < h {
                    let (u, d) = (inv(x, y - 1), inv(x, y + 1));
                    bad |= u <= 0.0 || d <= 0.0 || (u + d - 2.0 * c).abs() > thr * c;
                }
                m[y * w + x] = bad;
            }
        }
        m
    }

    /// Forget surfels that are stale, too far, or contradicted by the new depth map.
    fn prune(&mut self, f: &Frame, intr: &Intr, edges: &[bool], st: &mut Stats) {
        let cam = translation(&f.cam_to_world);
        let r2 = self.cfg.max_radius * self.cfg.max_radius;
        let margin = self.cfg.carve_margin;
        let mut doomed: Vec<usize> = Vec::new();
        for i in 0..self.meta.len() {
            let p = [self.pos[i * 4], self.pos[i * 4 + 1], self.pos[i * 4 + 2]];
            let dp = sub(p, cam);
            if dot(dp, dp) > r2 {
                st.far += 1;
                doomed.push(i);
                continue;
            }
            if f.time - self.meta[i].last_seen > self.cfg.max_age {
                st.aged += 1;
                doomed.push(i);
                continue;
            }

            // Visibility test against the current depth map.
            let pc = inv_xform_point(&f.cam_to_world, p);
            if let Some((u, v, d)) = intr.project(pc) {
                if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
                    continue;
                }
                let (x, y) = ((u * f.dw as f32) as usize, (v * f.dh as f32) as usize);
                let idx = y * f.dw + x;
                if edges[idx] {
                    continue;
                }
                let meas = f.depth[idx];
                if meas <= 0.0 {
                    continue;
                }
                let tol = meas * margin + self.pos[i * 4 + 3];
                st.visible += 1;
                if d < meas - tol {
                    st.seethru += 1;
                    // We now see *through* this surfel -> it is gone (moved / was noise).
                    let m = &mut self.meta[i];
                    m.conf -= 1.0;
                    if m.conf <= 0.0 {
                        st.carved += 1;
                        doomed.push(i);
                    }
                } else if (d - meas).abs() <= tol {
                    self.meta[i].last_seen = f.time;
                }
                // d > meas + tol: occluded -> keep, but don't refresh.
            }
        }
        // Remove from the back so swap_remove never moves an index still in `doomed`.
        doomed.sort_unstable();
        doomed.dedup();
        for &i in doomed.iter().rev() {
            self.remove(i);
        }
    }

    pub fn integrate(&mut self, f: &Frame) -> Stats {
        let mut st = Stats::default();
        let intr = Intr::from_proj(&f.proj);
        let edges = self.edge_mask(f.depth, f.dw, f.dh);
        if self.cfg.prune {
            self.prune(f, &intr, &edges, &mut st);
        }
        self.frame_no = self.frame_no.wrapping_add(1);

        let stride = self.cfg.stride.max(1);
        let base = self.cfg.base_voxel;
        let max_l = self.cfg.levels.saturating_sub(1);
        let cap = self.cfg.weight_cap;

        let (ox, oy) = (
            (self.cfg.phase * 5) % stride,
            (self.cfg.phase * 3 + 1) % stride,
        );

        // Pass 1 (optional): projective association. A sample that lands on an existing
        // surfel along its own pixel ray, within a depth tolerance, refines that surfel
        // (running average of position and colour). That is what stops a surface seen
        // twice with slightly different depth from becoming two surfaces.
        let mut merged = vec![false; f.dw * f.dh];
        if self.cfg.assoc > 0.0 && !self.meta.is_empty() {
            let (zb, ib) = self.render(&f.cam_to_world, &intr, f.dw, f.dh);
            for y in (oy..f.dh).step_by(stride) {
                for x in (ox..f.dw).step_by(stride) {
                    let idx = y * f.dw + x;
                    let d = f.depth[idx];
                    if d <= 0.0 || d > self.cfg.max_depth || edges[idx] || ib[idx] == u32::MAX {
                        continue;
                    }
                    let u = (x as f32 + 0.5) / f.dw as f32;
                    let v = (y as f32 + 0.5) / f.dh as f32;
                    let cx = ((u * f.cw as f32) as usize).min(f.cw - 1);
                    let cy = ((v * f.ch as f32) as usize).min(f.ch - 1);
                    let ci = (cy * f.cw + cx) * 4;
                    let gap = (zb[idx] - d).abs();
                    if gap > self.cfg.assoc * d + 0.02 {
                        let m = &self.meta[ib[idx] as usize];
                        let cd = (0..3)
                            .map(|a| (f.rgba[ci + a] as f32 - m.rgb[a]).abs())
                            .sum::<f32>()
                            / 3.0;
                        if self.cfg.layer <= 0.0 || gap > self.cfg.layer * d || cd > 45.0 {
                            continue;
                        }
                    }
                    merged[idx] = true;
                    let i = ib[idx] as usize;
                    if self.meta[i].upd == self.frame_no {
                        continue;
                    }
                    let pw = xform_point(&f.cam_to_world, intr.unproject(u, v, d));
                    let qs = self.sample_quality(d);
                    let (k, nw, nq) = self.blend(self.meta[i].w, self.meta[i].q, qs, cap);
                    let m = &mut self.meta[i];
                    #[allow(clippy::needless_range_loop)]
                    for a in 0..3 {
                        self.pos[i * 4 + a] += (pw[a] - self.pos[i * 4 + a]) * k;
                        m.rgb[a] += (f.rgba[ci + a] as f32 - m.rgb[a]) * k;
                        self.col[i * 4 + a] = m.rgb[a] as u8;
                    }
                    m.w = nw;
                    m.q = nq;
                    m.conf = (m.conf + 1.0).min(4.0);
                    m.last_seen = f.time;
                    m.upd = self.frame_no;
                    if let Some(l) = f.labels {
                        m.vote(l[idx]);
                    }
                    st.fused += 1;
                }
            }
        }
        for y in (oy..f.dh).step_by(stride) {
            for x in (ox..f.dw).step_by(stride) {
                let idx = y * f.dw + x;
                let d = f.depth[idx];
                if d <= 0.0 || d > self.cfg.max_depth || edges[idx] || merged[idx] {
                    continue;
                }
                let u = (x as f32 + 0.5) / f.dw as f32;
                let v = (y as f32 + 0.5) / f.dh as f32;
                let pw = xform_point(&f.cam_to_world, intr.unproject(u, v, d));
                let qs = self.sample_quality(d);
                let wn = if self.cfg.quality { qs } else { 1.0 };

                // Pixel footprint -> splat size and voxel level (coarser when far).
                let fp = intr.pixel_size(d, f.dw) * stride as f32;
                let l = ((fp / base).log2().ceil().max(0.0) as u8).min(max_l);
                let vs = base * (1u32 << l) as f32;
                let radius = (fp * 0.75).max(vs * 0.55);
                let key = Key {
                    l,
                    x: (pw[0] / vs).floor() as i32,
                    y: (pw[1] / vs).floor() as i32,
                    z: (pw[2] / vs).floor() as i32,
                };

                let cx = ((u * f.cw as f32) as usize).min(f.cw - 1);
                let cy = ((v * f.ch as f32) as usize).min(f.ch - 1);
                let ci = (cy * f.cw + cx) * 4;
                let rgb = [
                    f.rgba[ci] as f32,
                    f.rgba[ci + 1] as f32,
                    f.rgba[ci + 2] as f32,
                ];

                // finer data replaces coarse surfels covering the same spot (coarse-to-fine refinement)
                for cl in (l + 1)..=max_l {
                    let cvs = base * (1u32 << cl) as f32;
                    let ck = Key {
                        l: cl,
                        x: (pw[0] / cvs).floor() as i32,
                        y: (pw[1] / cvs).floor() as i32,
                        z: (pw[2] / cvs).floor() as i32,
                    };
                    if let Some(&ci) = self.index.get(&ck) {
                        self.remove(ci as usize);
                    }
                }

                if let Some(&i) = self.index.get(&key) {
                    let i = i as usize;
                    let (k, nw, nq) = self.blend(self.meta[i].w, self.meta[i].q, qs, cap);
                    let m = &mut self.meta[i];
                    for a in 0..3 {
                        self.pos[i * 4 + a] += (pw[a] - self.pos[i * 4 + a]) * k;
                        m.rgb[a] += (rgb[a] - m.rgb[a]) * k;
                        self.col[i * 4 + a] = m.rgb[a] as u8;
                    }
                    self.pos[i * 4 + 3] = self.pos[i * 4 + 3].min(radius).max(vs * 0.55);
                    m.w = nw;
                    m.q = nq;
                    m.conf = (m.conf + 1.0).min(4.0);
                    m.last_seen = f.time;
                    if let Some(l) = f.labels {
                        m.vote(l[idx]);
                    }
                    st.fused += 1;
                } else if self.meta.len() < self.cfg.max_surfels {
                    let i = self.meta.len() as u32;
                    self.index.insert(key, i);
                    self.pos.extend_from_slice(&[pw[0], pw[1], pw[2], radius]);
                    self.col
                        .extend_from_slice(&[rgb[0] as u8, rgb[1] as u8, rgb[2] as u8, 255]);
                    self.meta.push(Meta {
                        key,
                        w: wn,
                        conf: 1.0,
                        last_seen: f.time,
                        rgb,
                        upd: 0,
                        q: qs,
                        cls: f.labels.map_or(NO_CLASS, |l| l[idx]),
                        cls_n: u8::from(f.labels.is_some_and(|l| l[idx] != NO_CLASS)),
                    });
                    st.added += 1;
                }
            }
        }
        self.last = st;
        st
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coarse_to_fine_refines_wall() {
        let (w, h) = (96, 72);
        let proj = perspective(1.0, w as f32 / h as f32, 0.05, 100.0);
        let depth = vec![3.0f32; w * h]; // flat wall
        let rgba = vec![100u8; w * h * 4];
        let id = [
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
        ];
        let frame = |t: f32| Frame {
            rgba: &rgba,
            cw: w,
            ch: h,
            depth: &depth,
            dw: w,
            dh: h,
            proj,
            cam_to_world: id,
            time: t,
            labels: None,
        };
        let mut m = SurfelMap::new(Config::default());
        m.cfg.stride = 8;
        m.integrate(&frame(0.0));
        let (n_coarse, r_coarse) = (
            m.len(),
            (0..m.len()).map(|i| m.pos[i * 4 + 3]).fold(0f32, f32::max),
        );
        m.cfg.stride = 2;
        m.cfg.phase = 1;
        m.integrate(&frame(1.0));
        let r_fine = (0..m.len()).map(|i| m.pos[i * 4 + 3]).fold(0f32, f32::max);
        assert!(m.len() > n_coarse, "more points after refinement");
        assert!(
            r_fine < r_coarse,
            "coarse splats replaced: {r_coarse} -> {r_fine}"
        );
        // index and storage stay consistent after the replacements
        assert_eq!(m.pos.len(), m.len() * 4);
        assert_eq!(m.index.len(), m.len());
    }

    #[test]
    fn projective_association_merges_offset_surface() {
        let (w, h) = (96, 72);
        let proj = perspective(1.0, w as f32 / h as f32, 0.05, 100.0);
        let rgba = vec![100u8; w * h * 4];
        let id = [
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
        ];
        let run = |assoc: f32| {
            let mut m = SurfelMap::new(Config {
                carve_margin: 5.0, // isolate association from carving
                ..Config::default()
            });
            m.cfg.assoc = assoc;
            for (k, z) in [3.0f32, 3.12].iter().enumerate() {
                let depth = vec![*z; w * h]; // the same wall, 4 % further away the second time
                m.integrate(&Frame {
                    rgba: &rgba,
                    cw: w,
                    ch: h,
                    depth: &depth,
                    dw: w,
                    dh: h,
                    proj,
                    cam_to_world: id,
                    time: k as f32,
                    labels: None,
                });
            }
            m.len()
        };
        let (plain, merged) = (run(0.0), run(0.08));
        assert!(
            merged * 10 < plain * 7,
            "association should avoid a second wall: {plain} vs {merged}"
        );
    }

    #[test]
    fn layer_merging_joins_a_same_coloured_copy_far_behind() {
        let (w, h) = (96, 72);
        let proj = perspective(1.0, w as f32 / h as f32, 0.05, 100.0);
        let rgba = vec![100u8; w * h * 4];
        let id = [
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
        ];
        let run = |layer: f32| {
            let mut m = SurfelMap::new(Config {
                carve_margin: 5.0,
                ..Config::default()
            });
            m.cfg.assoc = 0.08;
            m.cfg.layer = layer;
            for (k, z) in [3.0f32, 3.9].iter().enumerate() {
                let depth = vec![*z; w * h]; // the same wall, 30 % further away the second time
                m.integrate(&Frame {
                    rgba: &rgba,
                    cw: w,
                    ch: h,
                    depth: &depth,
                    dw: w,
                    dh: h,
                    proj,
                    cam_to_world: id,
                    time: k as f32,
                    labels: None,
                });
            }
            m.len()
        };
        let (plain, layered) = (run(0.0), run(0.4));
        assert!(
            layered * 10 < plain * 7,
            "layers on one ray should merge: {plain} vs {layered}"
        );
    }

    #[test]
    fn a_clearly_better_sample_overrides_a_weak_one() {
        let (w, h) = (48, 36);
        let proj = perspective(1.0, w as f32 / h as f32, 0.05, 100.0);
        let rgba = vec![100u8; w * h * 4];
        let id = [
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
        ];
        let mean_z = |quality: bool| {
            let mut m = SurfelMap::new(Config {
                carve_margin: 5.0,
                ..Config::default()
            });
            m.cfg.quality = quality;
            m.cfg.stride = 4;
            for (k, (z, q)) in [(3.0f32, 0.1f32), (3.03, 1.0)].iter().enumerate() {
                m.cfg.frame_q = *q;
                let depth = vec![*z; w * h];
                m.integrate(&Frame {
                    rgba: &rgba,
                    cw: w,
                    ch: h,
                    depth: &depth,
                    dw: w,
                    dh: h,
                    proj,
                    cam_to_world: id,
                    time: k as f32,
                    labels: None,
                });
            }
            // the surfels on the optical axis
            let zs: Vec<f32> = (0..m.len())
                .filter(|&i| m.pos[i * 4].abs() < 0.3 && m.pos[i * 4 + 1].abs() < 0.3)
                .map(|i| -m.pos[i * 4 + 2])
                .collect();
            zs.iter().sum::<f32>() / zs.len() as f32
        };
        let (plain, weighted) = (mean_z(false), mean_z(true));
        // plain averaging lands about halfway (3.015); the quality rule trusts the good frame (3.03)
        assert!(
            (weighted - 3.03).abs() < (plain - 3.03).abs() * 0.6,
            "{plain} vs {weighted}"
        );
    }
}
