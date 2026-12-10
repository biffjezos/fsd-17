//! Rolling top-down memory (plan step 4): a world-anchored lattice of square cells around the rider that remembers, per cell, which
//! class the pictures said was there (a weighted vote), how high things reached above the ground and when it was last seen.
//! It is a ring buffer: a cell is stored at (i mod n, j mod n) together with its lattice position, so moving never copies anything
//! and a cell that scrolled out of the window is simply overwritten when the window reaches the opposite edge ("too far").
//! Old cells fade with a half-life ("too old"). Pictures come in as depth + a class per pixel + the camera pose (axes x right, y up,
//! z forward, camera-to-world rotation, position in metres; the world y axis is up, so heights are y differences).
//! Moving objects must not be passed in as static: the caller marks their pixels with `DYNAMIC` and they are skipped here.
use crate::ego::{Depth, M3, V3};

/// Cityscapes train ids, the classes of the segmentation network.
pub const CLASSES: usize = 19;
pub const ROAD: u8 = 0;
pub const SIDEWALK: u8 = 1;
pub const TERRAIN: u8 = 9;
pub const SKY: u8 = 10;
/// Pixels that carry no static scene (people, riders, vehicles: tracked separately, never baked into the grid) or no class.
pub const DYNAMIC: u8 = 255;

#[derive(Clone)]
struct Cell {
    tag: (i32, i32),
    w: [f32; CLASSES],
    hmax: f32,
    /// total vote weight
    sum: f32,
    /// time of the last update, seconds
    t: f32,
}

impl Cell {
    fn empty(tag: (i32, i32)) -> Self {
        Self {
            tag,
            w: [0.0; CLASSES],
            hmax: 0.0,
            sum: 0.0,
            t: 0.0,
        }
    }
}

/// One usable pixel lifted into the world: x, y (up), z, class, vote weight.
type WorldPoint = (f32, f32, f32, u8, f32);

/// What the memory says about one place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellView {
    pub class: u8,
    /// 0..1, grows with the number of agreeing observations and fades with age
    pub conf: f32,
    /// highest point seen above the ground, metres
    pub height: f32,
}

/// Classes that are the ground itself (their points also tell where the ground is).
fn is_ground(c: u8) -> bool {
    matches!(c, ROAD | SIDEWALK | TERRAIN)
}

pub struct Grid {
    pub n: usize,
    pub cell: f32,
    cells: Vec<Cell>,
    /// world y of the ground, estimated from the points the network calls road, sidewalk or terrain
    pub ground_y: f32,
    pub now: f32,
    /// seconds for the confidence of an unseen cell to halve
    pub half_life: f32,
    /// seconds for old votes in a cell to lose half their weight when the cell is seen again: what passes through (a car driving on) does not stay
    pub vote_half_life: f32,
    /// points farther than this (z, metres) are not used: the networks are not trusted there
    pub max_range: f32,
    /// pixel step through the depth map
    pub stride: usize,
}

impl Grid {
    /// `n` x `n` cells of `cell` metres (the window is n * cell wide); `cam_height`: where the ground is until points say otherwise.
    pub fn new(n: usize, cell: f32, cam_height: f32) -> Self {
        Self {
            n,
            cell,
            cells: vec![Cell::empty((i32::MIN, i32::MIN)); n * n],
            ground_y: -cam_height,
            now: 0.0,
            half_life: 20.0,
            vote_half_life: 10.0,
            max_range: 25.0,
            stride: 2,
        }
    }

    fn lattice(&self, x: f32, z: f32) -> (i32, i32) {
        (
            (x / self.cell).floor() as i32,
            (z / self.cell).floor() as i32,
        )
    }
    fn index(&self, (i, j): (i32, i32)) -> usize {
        let n = self.n as i32;
        (j.rem_euclid(n) as usize) * self.n + i.rem_euclid(n) as usize
    }

    /// Adds one picture. `labels` has `lw` x `lh` classes (`DYNAMIC` or `SKY` pixels are skipped); `hfov_deg` is the field of view of the
    /// picture width and `pic` the picture's width and height in any unit (the depth map may be squashed to another shape).
    #[allow(clippy::too_many_arguments)]
    pub fn integrate(
        &mut self,
        depth: &Depth,
        labels: &[u8],
        (lw, lh): (usize, usize),
        hfov_deg: f64,
        pic: (f64, f64),
        r: &M3,
        p: &V3,
        t: f32,
    ) {
        self.now = t;
        if depth.w == 0 || depth.h == 0 || lw == 0 || lh == 0 {
            return;
        }
        let f = (pic.0 / 2.0) / (hfov_deg / 2.0).to_radians().tan();
        let mut ground_ys: Vec<f32> = Vec::new();
        let step = self.stride.max(1);
        let (cols, rows) = (depth.w.div_ceil(step), depth.h.div_ceil(step));
        // one world point per sampled pixel (x, y, z, class, vote), None where unusable
        let mut pts: Vec<Option<WorldPoint>> = vec![None; cols * rows];
        for (vi, v) in (0..depth.h).step_by(step).enumerate() {
            for (ui, u) in (0..depth.w).step_by(step).enumerate() {
                let z = depth.z[v * depth.w + u];
                if !z.is_finite() || z <= 0.1 || z > self.max_range {
                    continue;
                }
                let cl = labels[((v * lh) / depth.h) * lw + (u * lw) / depth.w];
                if cl == DYNAMIC || cl == SKY || cl as usize >= CLASSES {
                    continue;
                }
                let zd = z as f64;
                let c = [
                    ((u as f64 + 0.5) / depth.w as f64 - 0.5) * pic.0 / f * zd,
                    -((v as f64 + 0.5) / depth.h as f64 - 0.5) * pic.1 / f * zd,
                    zd,
                ];
                let w = [
                    r[0][0] * c[0] + r[0][1] * c[1] + r[0][2] * c[2] + p[0],
                    r[1][0] * c[0] + r[1][1] * c[1] + r[1][2] * c[2] + p[1],
                    r[2][0] * c[0] + r[2][1] * c[1] + r[2][2] * c[2] + p[2],
                ];
                if is_ground(cl) && z < 12.0 {
                    ground_ys.push(w[1] as f32);
                }
                // nearer points are better measured
                let vote = 1.0 / (1.0 + (z / 8.0) * (z / 8.0));
                pts[vi * cols + ui] = Some((w[0] as f32, w[1] as f32, w[2] as f32, cl, vote));
            }
        }
        if ground_ys.len() >= 20 {
            ground_ys.sort_by(f32::total_cmp);
            let med = ground_ys[ground_ys.len() / 2];
            self.ground_y = 0.9 * self.ground_y + 0.1 * med;
        }
        // Far away one pixel row is several cells of ground: a quad of four neighbouring points that lie on one surface
        // (no depth jump) votes for every cell its footprint touches, so rays do not leave holes.
        for vi in 0..rows {
            for ui in 0..cols {
                let Some(q) = pts[vi * cols + ui] else {
                    continue;
                };
                let mut lo = (q.0, q.2);
                let mut hi = lo;
                let mut ymax = q.1;
                if vi + 1 < rows && ui + 1 < cols {
                    let nb = [
                        pts[vi * cols + ui + 1],
                        pts[(vi + 1) * cols + ui],
                        pts[(vi + 1) * cols + ui + 1],
                    ];
                    if nb.iter().all(|n| {
                        n.is_some_and(|n| {
                            n.3 == q.3 && (n.2 - q.2).abs() < 0.12 * q.2.max(1.0) + 0.3
                        })
                    }) {
                        for n in nb.into_iter().flatten() {
                            lo = (lo.0.min(n.0), lo.1.min(n.2));
                            hi = (hi.0.max(n.0), hi.1.max(n.2));
                            ymax = ymax.max(n.1);
                        }
                    }
                }
                let (i0, j0) = self.lattice(lo.0, lo.1);
                let (i1, j1) = self.lattice(hi.0, hi.1);
                let (i1, j1) = (i1.min(i0 + 8), j1.min(j0 + 8));
                for j in j0..=j1 {
                    for i in i0..=i1 {
                        let tag = (i, j);
                        let idx = self.index(tag);
                        let c = &mut self.cells[idx];
                        if c.tag != tag {
                            *c = Cell::empty(tag);
                        } else if t > c.t && c.t != t {
                            // older votes count less than what is seen now
                            let k = 0.5f32.powf((t - c.t) / self.vote_half_life.max(0.001));
                            c.w.iter_mut().for_each(|w| *w *= k);
                            c.sum *= k;
                        }
                        c.w[q.3 as usize] += q.4;
                        c.sum += q.4;
                        c.hmax = c.hmax.max(ymax - self.ground_y);
                        c.t = t;
                    }
                }
            }
        }
    }

    /// The memory at a world position, `None` when nothing was ever seen there (or too long ago to matter).
    pub fn at(&self, x: f32, z: f32) -> Option<CellView> {
        let tag = self.lattice(x, z);
        let c = &self.cells[self.index(tag)];
        if c.tag != tag || c.sum <= 0.0 {
            return None;
        }
        let (mut best, mut bw) = (0usize, -1.0f32);
        for (k, &w) in c.w.iter().enumerate() {
            if w > bw {
                best = k;
                bw = w;
            }
        }
        let age = (self.now - c.t).max(0.0);
        // evidence: 1 - exp(-sum), faded by age
        let conf = (1.0 - (-c.sum).exp()) * 0.5f32.powf(age / self.half_life.max(0.001));
        Some(CellView {
            class: best as u8,
            conf,
            height: c.hmax,
        })
    }

    /// A rider-up top-down picture, `px` x `px` RGBA pixels covering `range` metres to every side of the rider at `p`, who looks along `yaw_deg`
    /// (right positive, 0 = the world z axis). Unseen places are dark, faded places dim.
    /// Every seen cell whose centre lies within `radius` metres of (x, z): world position of the centre and what the memory says there.
    /// Used to draw the memory from any viewpoint.
    pub fn seen_cells(&self, x: f32, z: f32, radius: f32) -> Vec<(f32, f32, CellView)> {
        let (i0, j0) = self.lattice(x - radius, z - radius);
        let (i1, j1) = self.lattice(x + radius, z + radius);
        let r2 = radius * radius;
        let mut out = Vec::new();
        for j in j0..=j1 {
            for i in i0..=i1 {
                let (cx, cz) = ((i as f32 + 0.5) * self.cell, (j as f32 + 0.5) * self.cell);
                if (cx - x).powi(2) + (cz - z).powi(2) > r2 {
                    continue;
                }
                if let Some(v) = self.at(cx, cz) {
                    out.push((cx, cz, v));
                }
            }
        }
        out
    }
    pub fn render_rgba(&self, px: usize, range: f32, p: &V3, yaw_deg: f64) -> Vec<u8> {
        let mut out = vec![0u8; px * px * 4];
        let (s, c) = (
            yaw_deg.to_radians().sin() as f32,
            yaw_deg.to_radians().cos() as f32,
        );
        let half = px as f32 / 2.0;
        for py in 0..px {
            for pxx in 0..px {
                let right = (pxx as f32 + 0.5 - half) / half * range;
                let fwd = (half - (py as f32 + 0.5)) / half * range;
                // forward = (sin yaw, cos yaw), right = (cos yaw, -sin yaw) in (x, z)
                let x = p[0] as f32 + right * c + fwd * s;
                let z = p[2] as f32 - right * s + fwd * c;
                let o = (py * px + pxx) * 4;
                let mut seen = true;
                let col = match self.at(x, z) {
                    None => {
                        seen = false;
                        [10, 12, 18]
                    }
                    Some(v) => {
                        let base = class_color(v.class);
                        // things that stand up are lighter, the ground keeps its colour
                        let lift = (v.height / 3.0).clamp(0.0, 1.0) * 0.45;
                        let k = 0.25 + 0.75 * v.conf.clamp(0.0, 1.0);
                        [0, 1, 2].map(|i| {
                            let b = base[i] as f32;
                            ((b + (255.0 - b) * lift) * k + 10.0 * (1.0 - k)) as u8
                        })
                    }
                };
                out[o..o + 3].copy_from_slice(&col);
                // unseen places stay transparent: whatever is behind the picture shows through
                out[o + 3] = if seen { 255 } else { 0 };
            }
        }
        // the rider: a white arrowhead pointing up
        let (cx, cy) = (px as i32 / 2, px as i32 / 2);
        let a = (px as i32 / 40).max(3);
        for dy in -a..=a {
            let wdt = (dy + a) / 2;
            for dx in -wdt..=wdt {
                let (x, y) = (cx + dx, cy + dy);
                if x >= 0 && y >= 0 && (x as usize) < px && (y as usize) < px {
                    let o = (y as usize * px + x as usize) * 4;
                    out[o..o + 3].copy_from_slice(&[255, 255, 255]);
                }
            }
        }
        out
    }
}

/// Cityscapes palette, a little muted so that the arrow and the heights stand out.
pub fn class_color(c: u8) -> [u8; 3] {
    match c {
        0 => [90, 90, 100],   // road
        1 => [150, 140, 160], // sidewalk
        2 => [130, 100, 90],  // building
        3 => [150, 130, 130], // wall
        4 => [170, 150, 110], // fence
        5 => [160, 160, 160], // pole
        6 => [250, 170, 30],  // traffic light
        7 => [220, 220, 0],   // traffic sign
        8 => [70, 130, 60],   // vegetation
        9 => [140, 170, 100], // terrain
        11 => [220, 60, 60],  // person
        12 => [255, 0, 0],    // rider
        13 => [0, 0, 142],    // car
        14 => [0, 0, 70],     // truck
        15 => [0, 60, 100],   // bus
        16 => [0, 80, 100],   // train
        17 => [0, 0, 230],    // motorcycle
        18 => [119, 11, 32],  // bicycle
        _ => [100, 100, 100],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const I: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    /// a flat world seen by a level camera 1.5 m up: every pixel below the horizon is ground at the exact distance
    fn flat_depth(w: usize, h: usize, hfov: f64, cam_h: f64) -> (Depth, Vec<u8>) {
        let f = (w as f64 / 2.0) / (hfov / 2.0).to_radians().tan();
        let mut z = vec![0.0f32; w * h];
        let mut lab = vec![SKY; w * h];
        for v in 0..h {
            let dy = (v as f64 + 0.5 - h as f64 / 2.0) / f; // downwards per unit z
            if dy > 0.01 {
                for u in 0..w {
                    z[v * w + u] = (cam_h / dy) as f32;
                    lab[v * w + u] = ROAD;
                }
            }
        }
        (Depth { w, h, z }, lab)
    }

    #[test]
    fn flat_ground_is_remembered_as_road_at_height_zero() {
        let (d, lab) = flat_depth(160, 90, 70.0, 1.5);
        let mut g = Grid::new(128, 0.25, 1.5);
        g.integrate(
            &d,
            &lab,
            (160, 90),
            70.0,
            (160.0, 90.0),
            &I,
            &[0.0, 0.0, 0.0],
            1.0,
        );
        let v = g.at(0.0, 8.0).expect("seen");
        assert_eq!(v.class, ROAD);
        assert!(v.height < 0.2, "ground height {}", v.height);
        assert!(
            g.at(0.0, -3.0).is_none(),
            "behind the camera nothing is known"
        );
        assert!((g.ground_y + 1.5).abs() < 0.05, "ground y {}", g.ground_y);
    }

    #[test]
    fn old_cells_fade_and_scrolled_out_cells_are_forgotten() {
        let (d, lab) = flat_depth(160, 90, 70.0, 1.5);
        let mut g = Grid::new(64, 0.25, 1.5); // 16 m window
        g.integrate(
            &d,
            &lab,
            (160, 90),
            70.0,
            (160.0, 90.0),
            &I,
            &[0.0, 0.0, 0.0],
            0.0,
        );
        let fresh = g.at(0.0, 6.0).unwrap().conf;
        g.now = 20.0; // one half-life
        let old = g.at(0.0, 6.0).unwrap().conf;
        assert!((old / fresh - 0.5).abs() < 0.01, "{old} vs {fresh}");
        // the camera moves 40 m on: the lattice cell of z = 6 is reused by z = 22
        g.integrate(
            &d,
            &lab,
            (160, 90),
            70.0,
            (160.0, 90.0),
            &I,
            &[0.0, 0.0, 16.0],
            21.0,
        );
        assert!(g.at(0.0, 6.0).is_none() || g.at(0.0, 6.0).unwrap().conf < 0.5);
    }

    #[test]
    fn something_that_drove_through_does_not_stay() {
        let (d, mut lab) = flat_depth(160, 90, 70.0, 1.5);
        let mut g = Grid::new(128, 0.25, 1.5);
        // a "car" in the cell for 3 s, then road again: after 30 s of road the cell says road
        lab.iter_mut().for_each(|l| *l = 13);
        for k in 0..3 {
            g.integrate(
                &d,
                &lab,
                (160, 90),
                70.0,
                (160.0, 90.0),
                &I,
                &[0.0, 0.0, 0.0],
                k as f32,
            );
        }
        assert_eq!(g.at(0.0, 6.0).unwrap().class, 13);
        lab.iter_mut().for_each(|l| *l = ROAD);
        for k in 0..3 {
            g.integrate(
                &d,
                &lab,
                (160, 90),
                70.0,
                (160.0, 90.0),
                &I,
                &[0.0, 0.0, 0.0],
                30.0 + k as f32,
            );
        }
        assert_eq!(g.at(0.0, 6.0).unwrap().class, ROAD);
    }

    #[test]
    fn dynamic_pixels_are_not_baked_into_the_grid() {
        let (d, mut lab) = flat_depth(160, 90, 70.0, 1.5);
        lab.iter_mut().for_each(|l| *l = DYNAMIC);
        let mut g = Grid::new(128, 0.25, 1.5);
        g.integrate(
            &d,
            &lab,
            (160, 90),
            70.0,
            (160.0, 90.0),
            &I,
            &[0.0, 0.0, 0.0],
            1.0,
        );
        assert!(g.at(0.0, 8.0).is_none());
    }

    #[test]
    fn rendered_picture_has_the_arrow_and_the_road_ahead() {
        let (d, lab) = flat_depth(160, 90, 70.0, 1.5);
        let mut g = Grid::new(128, 0.25, 1.5);
        g.integrate(
            &d,
            &lab,
            (160, 90),
            70.0,
            (160.0, 90.0),
            &I,
            &[0.0, 0.0, 0.0],
            1.0,
        );
        let img = g.render_rgba(64, 16.0, &[0.0, 0.0, 0.0], 0.0);
        let px = |x: usize, y: usize| &img[(y * 64 + x) * 4..(y * 64 + x) * 4 + 3];
        assert_eq!(px(32, 32), &[255, 255, 255]); // the arrow
        assert_ne!(px(32, 20), &[10, 12, 18]); // road ahead is drawn
        assert_eq!(px(32, 50), &[10, 12, 18]); // behind: unseen
    }

    #[test]
    fn seen_cells_lists_only_what_was_seen_within_the_radius() {
        let mut g = Grid::new(40, 0.5, 1.4);
        // a flat floor of road, 8 x 8 m ahead, from a camera at the origin looking along +z
        let (w, h) = (32usize, 32usize);
        let mut z = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let _ = x;
                // rows below the horizon see the floor: z = f * height / (row - horizon)
                let row = y as f32 + 0.5 - h as f32 / 2.0;
                z[y * w + x] = if row > 0.5 {
                    (0.9 * w as f32 * 1.4 / row).min(60.0)
                } else {
                    300.0
                };
            }
        }
        let d = Depth { w, h, z };
        let labels = vec![ROAD; w * h];
        let r: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        g.integrate(
            &d,
            &labels,
            (w, h),
            70.0,
            (w as f64, h as f64),
            &r,
            &[0.0, 0.0, 0.0],
            0.0,
        );
        let all = g.seen_cells(0.0, 6.0, 30.0);
        let near = g.seen_cells(0.0, 6.0, 3.0);
        assert!(!all.is_empty(), "nothing seen");
        assert!(near.len() < all.len(), "radius does not cut");
        assert!(near
            .iter()
            .all(|(x, z, _)| (x * x + (z - 6.0) * (z - 6.0)).sqrt() <= 3.0 + 1e-3));
        assert!(all.iter().all(|c| c.2.class == ROAD));
    }
}
