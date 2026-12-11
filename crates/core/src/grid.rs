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
    /// summed picture colour (0..255 x weight) of what was seen far away (>= `FAR_MIN` m from the camera) and near (<= `NEAR_MAX` m), with the weights
    far: [f32; 3],
    far_w: f32,
    near: [f32; 3],
    near_w: f32,
    /// summed picture colour of EVERY class seen at any distance (what a standing thing, a car or a tree looked like in the camera)
    any: [f32; 3],
    any_w: f32,
    /// what a wall looked like at each height: summed colour and weight of one tile per `Grid::cell` metres from the ground up (only
    /// building, wall and fence points write here; allocated when the first one arrives)
    wall: Option<Vec<[f32; 4]>>,
}

/// Classes that are walls (building, wall, fence): their points also fill the vertical tiles of a cell.
/// The picture's colour (`rgb`, `dw` x `dh`, bilinear) where the world point `w` projects to; `None` behind the camera. `pic` is the picture's
/// width and height in any unit and the focal length in the same unit; `r`, `p` the camera-to-world rotation and position.
fn resample_ground(
    rgb: &[u8],
    (dw, dh): (usize, usize),
    (pw, ph, f): (f64, f64, f64),
    r: &M3,
    p: &V3,
    w: [f32; 3],
) -> Option<[u8; 3]> {
    let d = [w[0] as f64 - p[0], w[1] as f64 - p[1], w[2] as f64 - p[2]];
    // camera coordinates = r^T d
    let c = [
        r[0][0] * d[0] + r[1][0] * d[1] + r[2][0] * d[2],
        r[0][1] * d[0] + r[1][1] * d[1] + r[2][1] * d[2],
        r[0][2] * d[0] + r[1][2] * d[1] + r[2][2] * d[2],
    ];
    if c[2] <= 0.1 || rgb.len() < dw * dh * 3 {
        return None;
    }
    let u = ((c[0] / c[2]) * f / pw + 0.5) * dw as f64 - 0.5;
    let v = ((-c[1] / c[2]) * f / ph + 0.5) * dh as f64 - 0.5;
    let (u, v) = (u.clamp(0.0, dw as f64 - 1.0), v.clamp(0.0, dh as f64 - 1.0));
    let (u0, v0) = (u.floor() as usize, v.floor() as usize);
    let (u1, v1) = ((u0 + 1).min(dw - 1), (v0 + 1).min(dh - 1));
    let (fu, fv) = (u - u0 as f64, v - v0 as f64);
    let at = |x: usize, y: usize, k: usize| rgb[(y * dw + x) * 3 + k] as f64;
    let mut out = [0u8; 3];
    for (k, o) in out.iter_mut().enumerate() {
        let top = at(u0, v0, k) * (1.0 - fu) + at(u1, v0, k) * fu;
        let bot = at(u0, v1, k) * (1.0 - fu) + at(u1, v1, k) * fu;
        *o = (top * (1.0 - fv) + bot * fv).round() as u8;
    }
    Some(out)
}

/// Classes whose cells keep a column of vertical colour tiles: everything static that stands up (building, wall, fence, pole, light,
/// sign, vegetation, car, truck, bus, train). Ground and the moving classes (people, riders, bicycles, motorcycles) have none.
pub fn has_tiles(c: u8) -> bool {
    matches!(c, 2..=8 | 13..=16)
}

/// The tiles of one wall column are capped to this height (metres).
const WALL_MAX_M: f32 = 12.0;
/// The weight a wall tile's colour sums are capped to (in views at 6 m: a cell that has been seen this much hardly changes any more).
const WALL_CAP: f32 = 48.0;
/// The same for the mean colour of any cell.
const ANY_CAP: f32 = 48.0;
/// The least weight a wall tile needs before it shows (a few far views, or one close one).
const WALL_MIN: f32 = 0.3;
/// The least weight a cell's mean colour needs before it shows.
pub const ANY_MIN: f32 = 0.3;

/// How much one view counts: a view from 6 m is 1, from 3 m 4 (the most), from 12 m a quarter, from 24 m 1/16 (at least 0.05). Far views see a
/// wall or the ground at a fraction of the detail and, with depth errors, at the wrong place, so they must not wash out a close view.
fn view_weight(dist: f32) -> f32 {
    let k = 6.0 / dist.max(1.5);
    (k * k).clamp(0.05, 4.0)
}

/// Ground seen from at least this far counts as the far view, from at most `NEAR_MAX` as the near view (metres on the ground from the camera).
pub const FAR_MIN: f32 = 8.0;
pub const NEAR_MAX: f32 = 4.0;
/// The weight a cell's colour sums are capped to, so that new views still move them.
const COLOUR_CAP: f32 = 24.0;

impl Cell {
    fn empty(tag: (i32, i32)) -> Self {
        Self {
            tag,
            w: [0.0; CLASSES],
            hmax: 0.0,
            sum: 0.0,
            t: 0.0,
            far: [0.0; 3],
            far_w: 0.0,
            near: [0.0; 3],
            near_w: 0.0,
            any: [0.0; 3],
            any_w: 0.0,
            wall: None,
        }
    }
    /// Adds one picture colour to the wall tiles `b0..=b1` (counted from the ground up).
    fn add_wall(&mut self, b0: usize, b1: usize, rgb: [u8; 3], w: f32) {
        let tiles = self.wall.get_or_insert_with(Default::default);
        if tiles.len() <= b1 {
            tiles.resize(b1 + 1, [0.0; 4]);
        }
        for t in &mut tiles[b0..=b1] {
            for k in 0..3 {
                t[k] += rgb[k] as f32 * w;
            }
            t[3] += w;
            if t[3] > WALL_CAP {
                let k = WALL_CAP / t[3];
                t.iter_mut().for_each(|v| *v *= k);
            }
        }
    }
    fn add_any(&mut self, rgb: [u8; 3], w: f32) {
        for (a, &v) in self.any.iter_mut().zip(rgb.iter()) {
            *a += v as f32 * w;
        }
        self.any_w += w;
        if self.any_w > ANY_CAP {
            let k = ANY_CAP / self.any_w;
            self.any.iter_mut().for_each(|v| *v *= k);
            self.any_w = ANY_CAP;
        }
    }
    fn add_colour(&mut self, rgb: [u8; 3], dist: f32) {
        let (sum, w) = if dist >= FAR_MIN {
            (&mut self.far, &mut self.far_w)
        } else if dist <= NEAR_MAX {
            (&mut self.near, &mut self.near_w)
        } else {
            return;
        };
        for k in 0..3 {
            sum[k] += rgb[k] as f32;
        }
        *w += 1.0;
        if *w > COLOUR_CAP {
            let k = COLOUR_CAP / *w;
            sum.iter_mut().for_each(|v| *v *= k);
            *w = COLOUR_CAP;
        }
    }
}

/// What the memory knows about one cell, for the learned ground renderer: the majority class and the far and near colours (0..255) with their weights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellSample {
    pub class: u8,
    pub far: Option<[f32; 3]>,
    pub far_w: f32,
    pub near: Option<[f32; 3]>,
    pub near_w: f32,
    /// the colour of any class, any distance (for standing things)
    pub any: Option<[f32; 3]>,
    pub any_w: f32,
}

/// One usable pixel lifted into the world: x, y (up), z, class, vote weight, picture colour, ground distance from the camera.
type WorldPoint = (f32, f32, f32, u8, f32, [u8; 3], f32);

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

/// A person, rider, motorcycle or bicycle seen recently: where it was last seen on the ground (memory coordinates, metres) and what it is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mover {
    pub x: f32,
    pub z: f32,
    /// Cityscapes class: 11 person, 12 rider, 17 motorcycle, 18 bicycle
    pub class: u8,
    pub t_last: f32,
    /// how many pictures saw it
    pub seen: u32,
    /// the mean picture colour of its pixels (0..255); black when the picture had no colours
    pub colour: [u8; 3],
}

/// Things that move are not baked into the static memory (`DYNAMIC`); they are tracked here instead: every picture's blobs of person, rider,
/// motorcycle and bicycle pixels become one position each (median depth of the blob, centre of the blob), matched to a known mover within
/// `link_m` metres or started as a new one, and forgotten `keep_s` seconds after they were last seen.
pub struct Movers {
    pub list: Vec<Mover>,
    pub keep_s: f32,
    pub link_m: f32,
    /// blobs smaller than this many label pixels are noise
    pub min_px: usize,
}

impl Default for Movers {
    fn default() -> Self {
        Self::new()
    }
}

fn is_mover(c: u8) -> bool {
    matches!(c, 11 | 12 | 17 | 18)
}

impl Movers {
    pub fn new() -> Self {
        Self {
            list: Vec::new(),
            keep_s: 6.0,
            link_m: 1.5,
            min_px: 12,
        }
    }

    /// Adds one picture. `depth` in metres of the memory (already scaled), `labels` `lw` x `lh` Cityscapes classes, `r` and `p` the camera
    /// pose in memory coordinates (the same as for `Grid::integrate`).
    #[allow(clippy::too_many_arguments)]
    pub fn observe(
        &mut self,
        depth: &Depth,
        labels: &[u8],
        (lw, lh): (usize, usize),
        hfov_deg: f64,
        pic: (f64, f64),
        r: &M3,
        p: &V3,
        t: f32,
        rgb: Option<&[u8]>,
    ) {
        self.list.retain(|m| t - m.t_last <= self.keep_s);
        if depth.w == 0 || depth.h == 0 || lw == 0 || lh == 0 {
            return;
        }
        let f = (pic.0 / 2.0) / (hfov_deg / 2.0).to_radians().tan();
        let mut seen = vec![false; lw * lh];
        for start in 0..lw * lh {
            if seen[start] || !is_mover(labels[start]) {
                continue;
            }
            // flood fill of one blob of the same class
            let class = labels[start];
            let (mut stack, mut px) = (vec![start], Vec::new());
            seen[start] = true;
            while let Some(i) = stack.pop() {
                px.push(i);
                let (x, y) = (i % lw, i / lw);
                let mut push = |j: usize| {
                    if !seen[j] && labels[j] == class {
                        seen[j] = true;
                        stack.push(j);
                    }
                };
                if x > 0 {
                    push(i - 1);
                }
                if x + 1 < lw {
                    push(i + 1);
                }
                if y > 0 {
                    push(i - lw);
                }
                if y + 1 < lh {
                    push(i + lw);
                }
            }
            if px.len() < self.min_px {
                continue;
            }
            let mut zs: Vec<f32> = px
                .iter()
                .filter_map(|&i| {
                    let (x, y) = (i % lw, i / lw);
                    let z = depth.z[(y * depth.h / lh) * depth.w + x * depth.w / lw];
                    (z.is_finite() && z > 0.1).then_some(z)
                })
                .collect();
            if zs.len() < self.min_px / 2 {
                continue;
            }
            zs.sort_by(f32::total_cmp);
            let z = zs[zs.len() / 2] as f64;
            let (cx, cy) = px.iter().fold((0.0f64, 0.0f64), |a, &i| {
                (a.0 + (i % lw) as f64, a.1 + (i / lw) as f64)
            });
            let n = px.len() as f64;
            let (u, v) = ((cx / n + 0.5) / lw as f64, (cy / n + 0.5) / lh as f64);
            let c = [(u - 0.5) * pic.0 / f * z, -(v - 0.5) * pic.1 / f * z, z];
            let wx = r[0][0] * c[0] + r[0][1] * c[1] + r[0][2] * c[2] + p[0];
            let wz = r[2][0] * c[0] + r[2][1] * c[1] + r[2][2] * c[2] + p[2];
            let (wx, wz) = (wx as f32, wz as f32);
            // the mean colour of the blob, read from the picture at the depth size
            let colour = rgb
                .filter(|c| c.len() >= depth.w * depth.h * 3)
                .map(|c| {
                    let mut sum = [0u32; 3];
                    for &i in &px {
                        let (x, y) = (i % lw, i / lw);
                        let o = ((y * depth.h / lh) * depth.w + x * depth.w / lw) * 3;
                        for k in 0..3 {
                            sum[k] += c[o + k] as u32;
                        }
                    }
                    sum.map(|v| (v / px.len() as u32) as u8)
                })
                .unwrap_or([0, 0, 0]);
            let near = self
                .list
                .iter_mut()
                .filter(|m| (m.x - wx).hypot(m.z - wz) <= self.link_m)
                .min_by(|a, b| {
                    (a.x - wx)
                        .hypot(a.z - wz)
                        .total_cmp(&(b.x - wx).hypot(b.z - wz))
                });
            match near {
                Some(m) => {
                    m.x = 0.5 * m.x + 0.5 * wx;
                    m.z = 0.5 * m.z + 0.5 * wz;
                    m.class = class;
                    m.t_last = t;
                    m.seen += 1;
                    if rgb.is_some() {
                        m.colour =
                            [0, 1, 2].map(|k| ((m.colour[k] as u16 + colour[k] as u16) / 2) as u8);
                    }
                }
                None => self.list.push(Mover {
                    x: wx,
                    z: wz,
                    class,
                    t_last: t,
                    seen: 1,
                    colour,
                }),
            }
        }
    }

    /// The movers seen within the last `keep_s` seconds.
    pub fn alive(&self, now: f32) -> Vec<Mover> {
        self.list
            .iter()
            .filter(|m| now - m.t_last <= self.keep_s)
            .copied()
            .collect()
    }
}

/// Camera height above the ground in the depth network's own metres: the median distance of the points the network calls road, sidewalk
/// or terrain below the camera (`r` turns camera axes into world axes with y up, so a gravity-corrected `r` makes this the height above
/// the ground whatever the tilt). `None` when fewer than 8 % of the sampled pixels are ground within `max_z`, or fewer than 40 points.
pub fn camera_height(
    depth: &Depth,
    labels: &[u8],
    (lw, lh): (usize, usize),
    hfov_deg: f64,
    pic: (f64, f64),
    r: &M3,
    max_z: f32,
) -> Option<f32> {
    if depth.w == 0 || depth.h == 0 || lw == 0 || lh == 0 {
        return None;
    }
    let f = (pic.0 / 2.0) / (hfov_deg / 2.0).to_radians().tan();
    let step = 2usize;
    let (mut ys, mut sampled) = (Vec::new(), 0usize);
    for v in (0..depth.h).step_by(step) {
        for u in (0..depth.w).step_by(step) {
            sampled += 1;
            let z = depth.z[v * depth.w + u];
            if !z.is_finite() || z <= 0.1 || z > max_z {
                continue;
            }
            let cl = labels[((v * lh) / depth.h) * lw + (u * lw) / depth.w];
            if !is_ground(cl) {
                continue;
            }
            let zd = z as f64;
            let c = [
                ((u as f64 + 0.5) / depth.w as f64 - 0.5) * pic.0 / f * zd,
                -((v as f64 + 0.5) / depth.h as f64 - 0.5) * pic.1 / f * zd,
                zd,
            ];
            ys.push((r[1][0] * c[0] + r[1][1] * c[1] + r[1][2] * c[2]) as f32);
        }
    }
    if ys.len() < 40 || (ys.len() as f32) < 0.08 * sampled as f32 {
        return None;
    }
    ys.sort_by(f32::total_cmp);
    let h = -ys[ys.len() / 2];
    (h > 0.05).then_some(h)
}

/// Metric scale from the known height of the camera above the ground: depth and travel are multiplied by `cam_h` over the ground distance
/// the depth network measures, smoothed over pictures (log average), so the memory is in metres. A picture without enough ground keeps
/// the last value (1.0 before the first good picture). The factor is the median over the last nine pictures that had ground, so a
/// single odd picture does not move it.
pub struct HeightScale {
    /// the true camera height, metres
    pub cam_h: f32,
    s: Option<f32>,
    /// log of the factor of the last pictures that had ground (the median of these is the factor in use)
    hist: Vec<f32>,
    /// the last ground distance below the camera in the network's metres
    pub last_h: Option<f32>,
}

impl HeightScale {
    pub fn new(cam_h: f32) -> Self {
        Self {
            cam_h,
            s: None,
            hist: Vec::new(),
            last_h: None,
        }
    }
    /// Current factor (1.0 until a picture had ground).
    pub fn value(&self) -> f32 {
        self.s.unwrap_or(1.0)
    }
    /// Feeds one picture (depth in the network's metres, as it came out of the network); returns the factor to apply to it.
    pub fn update(
        &mut self,
        depth: &Depth,
        labels: &[u8],
        ls: (usize, usize),
        hfov_deg: f64,
        pic: (f64, f64),
        r: &M3,
    ) -> f32 {
        if let Some(h) = camera_height(depth, labels, ls, hfov_deg, pic, r, 25.0) {
            self.last_h = Some(h);
            self.hist.push((self.cam_h / h).clamp(0.05, 4.0).ln());
            if self.hist.len() > 9 {
                self.hist.remove(0);
            }
            let mut v = self.hist.clone();
            v.sort_by(f32::total_cmp);
            self.s = Some(v[v.len() / 2].exp());
        }
        self.value()
    }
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
    /// keep what walls looked like at each height (vertical tiles of `cell` metres)
    pub wall_tiles: bool,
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
            wall_tiles: true,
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

    /// Adds one picture without colours.
    #[allow(clippy::too_many_arguments)]
    pub fn integrate(
        &mut self,
        depth: &Depth,
        labels: &[u8],
        lab_size: (usize, usize),
        hfov_deg: f64,
        pic: (f64, f64),
        r: &M3,
        p: &V3,
        t: f32,
    ) {
        self.integrate_rgb(depth, labels, lab_size, hfov_deg, pic, r, p, t, None);
    }

    /// Adds one picture. `labels` has `lw` x `lh` classes (`DYNAMIC` or `SKY` pixels are skipped); `hfov_deg` is the field of view of the
    /// picture width and `pic` the picture's width and height in any unit (the depth map may be squashed to another shape).
    #[allow(clippy::too_many_arguments)]
    pub fn integrate_rgb(
        &mut self,
        depth: &Depth,
        labels: &[u8],
        lab_size: (usize, usize),
        hfov_deg: f64,
        pic: (f64, f64),
        r: &M3,
        p: &V3,
        t: f32,
        rgb: Option<&[u8]>,
    ) {
        self.integrate_full(depth, labels, lab_size, hfov_deg, pic, r, p, t, rgb, None);
    }

    /// Like `integrate_rgb`, with `hires` = the camera picture itself (RGB, width, height) for the colour of the ground: a cell reads the
    /// picture where it projects to, and one picture row far away covers metres of road, so more rows mean more detail along it.
    #[allow(clippy::too_many_arguments)]
    pub fn integrate_full(
        &mut self,
        depth: &Depth,
        labels: &[u8],
        (lw, lh): (usize, usize),
        hfov_deg: f64,
        pic: (f64, f64),
        r: &M3,
        p: &V3,
        t: f32,
        rgb: Option<&[u8]>,
        hires: Option<(&[u8], usize, usize)>,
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
                let col = match rgb {
                    Some(c) if c.len() >= (v * depth.w + u) * 3 + 3 => {
                        let o = (v * depth.w + u) * 3;
                        [c[o], c[o + 1], c[o + 2]]
                    }
                    _ => [0, 0, 0],
                };
                let dist = ((w[0] - p[0]).powi(2) + (w[2] - p[2]).powi(2)).sqrt() as f32;
                pts[vi * cols + ui] = Some((
                    w[0] as f32,
                    w[1] as f32,
                    w[2] as f32,
                    cl,
                    vote,
                    col,
                    if rgb.is_some() { dist } else { -1.0 },
                ));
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
                let mut ymin = q.1;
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
                            ymin = ymin.min(n.1);
                        }
                    }
                }
                let (i0, j0) = self.lattice(lo.0, lo.1);
                let (i1, j1) = self.lattice(hi.0, hi.1);
                // a footprint is at most 2 m wide, whatever the cell size
                let cap = ((2.0 / self.cell).round() as i32).max(2);
                let (i1, j1) = (i1.min(i0 + cap), j1.min(j0 + cap));
                let max_band = (WALL_MAX_M / self.cell) as usize;
                let bands = (has_tiles(q.3) && self.wall_tiles && q.6 >= 0.0).then(|| {
                    let b = |y: f32| {
                        (((y - self.ground_y) / self.cell).floor().max(0.0) as usize).min(max_band)
                    };
                    (b(ymin), b(ymax))
                });
                for j in j0..=j1 {
                    for i in i0..=i1 {
                        let tag = (i, j);
                        // Ground: the colour of a cell is read from the picture at the place the cell projects to, not copied from the
                        // pixel that happened to cast the footprint (a footprint is several cells long along the road: copying smeared the
                        // texture into stripes along it). Everything else keeps the pixel's own colour.
                        let col = match rgb {
                            Some(c) if is_ground(q.3) => resample_ground(
                                hires.map_or(c, |h| h.0),
                                hires.map_or((depth.w, depth.h), |h| (h.1, h.2)),
                                (pic.0, pic.1, f),
                                r,
                                p,
                                [
                                    (i as f32 + 0.5) * self.cell,
                                    q.1,
                                    (j as f32 + 0.5) * self.cell,
                                ],
                            )
                            .unwrap_or(q.5),
                            _ => q.5,
                        };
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
                        if q.6 >= 0.0 {
                            c.add_any(col, view_weight(q.6));
                            if is_ground(q.3) {
                                c.add_colour(col, q.6);
                            }
                            if let Some((b0, b1)) = bands {
                                c.add_wall(b0, b1, q.5, view_weight(q.6));
                            }
                        }
                        c.hmax = c.hmax.max(ymax - self.ground_y);
                        c.t = t;
                    }
                }
            }
        }
    }

    /// The lattice position (cell column, row) of a world position.
    pub fn lattice_of(&self, x: f32, z: f32) -> (i32, i32) {
        self.lattice(x, z)
    }

    /// The colours and class of the cell at a lattice position; `None` when it holds nothing (or another place, scrolled over).
    pub fn sample(&self, tag: (i32, i32)) -> Option<CellSample> {
        let c = &self.cells[self.index(tag)];
        if c.tag != tag || c.sum <= 0.0 {
            return None;
        }
        let best = (0..CLASSES)
            .max_by(|&a, &b| c.w[a].total_cmp(&c.w[b]))
            .unwrap_or(0) as u8;
        let mean = |s: [f32; 3], w: f32| (w > 0.0).then(|| s.map(|v| v / w));
        Some(CellSample {
            class: best,
            far: mean(c.far, c.far_w),
            far_w: c.far_w,
            near: mean(c.near, c.near_w),
            near_w: c.near_w,
            any: mean(c.any, c.any_w),
            any_w: c.any_w,
        })
    }

    /// What a wall looked like at each height in the cell at a lattice position: one colour per tile of `cell` metres from the ground up,
    /// `None` for a tile no wall point has landed in. Empty when the cell has no wall tiles.
    pub fn wall_tiles_of(&self, tag: (i32, i32)) -> Vec<Option<[u8; 3]>> {
        let c = &self.cells[self.index(tag)];
        match (&c.wall, c.tag == tag) {
            (Some(t), true) => t
                .iter()
                .map(|t| (t[3] >= WALL_MIN).then(|| [0, 1, 2].map(|k| (t[k] / t[3]) as u8)))
                .collect(),
            _ => Vec::new(),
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

/// A column of wall tiles as drawable bands: `nb` tiles from the ground up, `group` tiles at a time averaged into one (a tile smaller than
/// about 2 screen pixels is not worth a patch), runs of nearly the same colour merged. A tile nobody saw takes `own`, the cell's mean colour.
/// Returns (first tile, one past the last tile, colour).
pub fn tile_bands(
    tiles: &[Option<[u8; 3]>],
    own: [u8; 3],
    nb: usize,
    group: usize,
) -> Vec<(usize, usize, [u8; 3])> {
    let group = group.max(1);
    let mut cols: Vec<[u8; 3]> = Vec::with_capacity(nb.div_ceil(group));
    let mut b = 0;
    while b < nb {
        let e = (b + group).min(nb);
        let (mut sum, mut n) = ([0u32; 3], 0u32);
        for t in tiles.iter().take(e).skip(b).flatten() {
            for k in 0..3 {
                sum[k] += t[k] as u32;
            }
            n += 1;
        }
        cols.push(if n == 0 {
            own
        } else {
            sum.map(|v| (v / n) as u8)
        });
        b = e;
    }
    let q8 = |c: [u8; 3]| c.map(|v| v / 16);
    let mut out: Vec<(usize, usize, [u8; 3])> = Vec::new();
    for (g, c) in cols.iter().enumerate() {
        let (t0, t1) = (g * group, ((g + 1) * group).min(nb));
        match out.last_mut() {
            Some(last) if q8(last.2) == q8(*c) => last.1 = t1,
            _ => out.push((t0, t1, *c)),
        }
    }
    out
}

/// Which standing cells get their wall tiles when a drawing may hold only `budget` patches. `wants` lists how many patches each cell would
/// need, FAR to NEAR (the order of drawing). The budget goes to the NEAR cells first: they are large on the screen, and the far ones are
/// the ones that can do with one mean-colour face. (Allocating far first left the nearest walls with nothing at all.)
pub fn tile_budget(wants: &[usize], budget: usize) -> Vec<bool> {
    let mut left = budget;
    let mut ok = vec![false; wants.len()];
    for (k, &w) in wants.iter().enumerate().rev() {
        if w <= left {
            left -= w;
            ok[k] = true;
        } else {
            left = 0;
        }
    }
    ok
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

    /// A flat road seen from 1.4 m with every depth 3 times too far: the height scale must come out near 1/3, and near 1 for true depth.
    fn road_picture(k: f32) -> (Depth, Vec<u8>) {
        let (w, h) = (48usize, 48usize);
        let f = (w as f32 / 2.0) / (35.0f32.to_radians()).tan();
        let mut z = vec![60.0f32; w * h];
        for y in 0..h {
            let row = y as f32 + 0.5 - h as f32 / 2.0;
            if row > 1.0 {
                // ray (x, -row/f, 1) hits the road y = -1.4 at z = 1.4 f / row
                for x in 0..w {
                    z[y * w + x] = (1.4 * f / row) * k;
                }
            }
        }
        let labels: Vec<u8> = (0..w * h)
            .map(|i| {
                if (i / w) as f32 + 0.5 > h as f32 / 2.0 + 1.0 {
                    ROAD
                } else {
                    SKY
                }
            })
            .collect();
        (Depth { w, h, z }, labels)
    }

    #[test]
    fn height_scale_undoes_a_wrong_depth_scale() {
        let r: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for (k, want) in [(1.0f32, 1.0f32), (3.0, 1.0 / 3.0), (0.5, 2.0)] {
            let (d, l) = road_picture(k);
            let mut hs = HeightScale::new(1.4);
            let s = hs.update(&d, &l, (48, 48), 70.0, (48.0, 48.0), &r);
            assert!(
                (s / want - 1.0).abs() < 0.12,
                "depth x{k}: scale {s}, want {want}"
            );
        }
        // no ground in the picture: the factor stays 1
        let (d, mut l) = road_picture(3.0);
        l.iter_mut().for_each(|c| *c = SKY);
        let mut hs = HeightScale::new(1.4);
        assert_eq!(hs.update(&d, &l, (48, 48), 70.0, (48.0, 48.0), &r), 1.0);
    }

    #[test]
    fn a_large_window_keeps_the_street_behind_the_rider_a_small_one_forgets_it() {
        let road = |g: &mut Grid, z0: f64, t: f32| {
            let (d, l) = road_picture(1.0);
            let r: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            g.integrate(&d, &l, (48, 48), 70.0, (48.0, 48.0), &r, &[0.0, 0.0, z0], t);
        };
        for (n, keeps) in [(400usize, true), (160, false)] {
            let mut g = Grid::new(n, 0.25, 1.4);
            g.half_life = 1e6;
            road(&mut g, 0.0, 0.0);
            // (a tiny 48 px picture leaves gaps between rows, so look for any cell near 5 m instead of one exact cell)
            let near = |g: &Grid| !g.seen_cells(0.0, 5.0, 2.5).is_empty();
            assert!(
                near(&g),
                "window {n}: the first picture shows nothing near 5 m"
            );
            // the rider drives 60 m on, seeing new road on the way
            for k in 1..=12 {
                road(&mut g, 5.0 * k as f64, k as f32);
            }
            assert_eq!(near(&g), keeps, "window {n}");
        }
    }

    #[test]
    fn standing_things_and_movers_keep_the_colour_the_camera_saw() {
        // a wall (class building 2) 6 m ahead painted orange, a person blob painted blue in front of a grey road
        let (w, h) = (48usize, 48usize);
        let d = Depth {
            w,
            h,
            z: vec![6.0; w * h],
        };
        let mut labels = vec![2u8; w * h];
        for y in 20..28 {
            for x in 22..26 {
                labels[y * w + x] = 11;
            }
        }
        let mut rgb = vec![0u8; w * h * 3];
        for i in 0..w * h {
            let c = if labels[i] == 11 {
                [20, 30, 200]
            } else {
                [220, 120, 10]
            };
            rgb[i * 3..i * 3 + 3].copy_from_slice(&c);
        }
        let r: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut g = Grid::new(160, 0.25, 1.5);
        g.integrate_rgb(
            &d,
            &labels,
            (w, h),
            70.0,
            (48.0, 48.0),
            &r,
            &[0.0, 0.0, 0.0],
            0.0,
            Some(&rgb),
        );
        let tag = g.lattice_of(0.0, 6.0);
        let s = g.sample(tag).expect("the wall cell is seen");
        let any = s.any.expect("a standing class keeps its colour");
        assert!(s.any_w >= 2.0 && any[0] > 180.0 && any[2] < 60.0, "{any:?}");
        // a mover carries the colour of its own pixels, not of the wall behind
        let mut m = Movers::new();
        m.observe(
            &d,
            &labels,
            (w, h),
            70.0,
            (48.0, 48.0),
            &r,
            &[0.0, 0.0, 0.0],
            0.0,
            Some(&rgb),
        );
        assert_eq!(m.list.len(), 1);
        let c = m.list[0].colour;
        assert!(c[2] > 150 && c[0] < 60, "{c:?}");
        // without a picture the colour stays black and nothing is invented
        let mut m2 = Movers::new();
        m2.observe(
            &d,
            &labels,
            (w, h),
            70.0,
            (48.0, 48.0),
            &r,
            &[0.0, 0.0, 0.0],
            0.0,
            None,
        );
        assert_eq!(m2.list[0].colour, [0, 0, 0]);
    }

    #[test]
    fn movers_are_placed_followed_and_forgotten() {
        // a wall 10 m ahead, a person blob in the middle of the picture
        let (w, h) = (48usize, 48usize);
        let d = Depth {
            w,
            h,
            z: vec![10.0; w * h],
        };
        let mut labels = vec![ROAD; w * h];
        for y in 20..28 {
            for x in 22..26 {
                labels[y * w + x] = 11;
            }
        }
        let r: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut m = Movers::new();
        m.observe(
            &d,
            &labels,
            (w, h),
            70.0,
            (48.0, 48.0),
            &r,
            &[0.0, 0.0, 0.0],
            0.0,
            None,
        );
        assert_eq!(m.list.len(), 1, "one blob, one mover");
        let a = m.list[0];
        // the blob is centred horizontally (x about 0) and 10 m ahead
        assert!(
            a.x.abs() < 0.4 && (a.z - 10.0).abs() < 0.01,
            "placed at ({}, {})",
            a.x,
            a.z
        );
        assert_eq!(a.class, 11);
        // the next picture, the person a little to the right: the same mover, moved
        let mut labels2 = vec![ROAD; w * h];
        for y in 20..28 {
            for x in 24..28 {
                labels2[y * w + x] = 11;
            }
        }
        m.observe(
            &d,
            &labels2,
            (w, h),
            70.0,
            (48.0, 48.0),
            &r,
            &[0.0, 0.0, 0.0],
            1.0,
            None,
        );
        assert_eq!(m.list.len(), 1, "tracked, not duplicated");
        assert_eq!(m.list[0].seen, 2);
        assert!(m.list[0].x > a.x, "moved right");
        // nothing seen for longer than keep_s: forgotten
        assert_eq!(m.alive(1.0).len(), 1);
        assert!(m.alive(1.0 + 7.0).is_empty());
        // a speck of 3 pixels is noise
        let mut labels3 = vec![ROAD; w * h];
        labels3[100] = 11;
        labels3[101] = 11;
        let mut m2 = Movers::new();
        m2.observe(
            &d,
            &labels3,
            (w, h),
            70.0,
            (48.0, 48.0),
            &r,
            &[0.0, 0.0, 0.0],
            0.0,
            None,
        );
        assert!(m2.list.is_empty());
    }

    /// A flat wall 6 m ahead, striped in height (15 cm red, 15 cm blue): the colour of a point depends only on its world height.
    fn striped_wall(cell: f32) -> Vec<Option<[u8; 3]>> {
        striped_wall_of(cell, 2)
    }

    fn striped_wall_of(cell: f32, class: u8) -> Vec<Option<[u8; 3]>> {
        let (w, h, hfov) = (320usize, 180usize, 70.0f64);
        let f = (w as f64 / 2.0) / (hfov / 2.0).to_radians().tan();
        let z0 = 6.0f64;
        let (mut z, mut rgb) = (vec![0.0f32; w * h], vec![0u8; w * h * 3]);
        for v in 0..h {
            let y = -((v as f64 + 0.5) - h as f64 / 2.0) / f * z0;
            let red = ((y + 1.5) / 0.15).floor() as i64 % 2 == 0;
            for u in 0..w {
                z[v * w + u] = z0 as f32;
                let o = (v * w + u) * 3;
                rgb[o..o + 3].copy_from_slice(if red { &[255, 0, 0] } else { &[0, 0, 255] });
            }
        }
        let lab = vec![class; w * h];
        let mut g = Grid::new(256, cell, 1.5);
        g.integrate_rgb(
            &Depth { w, h, z },
            &lab,
            (w, h),
            hfov,
            (w as f64, h as f64),
            &I,
            &[0.0, 0.0, 0.0],
            1.0,
            Some(&rgb),
        );
        g.wall_tiles_of(g.lattice_of(0.0, z0 as f32))
    }

    /// Mean absolute red difference between neighbouring tiles that were seen (how much detail the tiles keep).
    fn contrast(t: &[Option<[u8; 3]>]) -> f32 {
        let d: Vec<f32> = t
            .windows(2)
            .filter_map(|w| Some((w[0]?[0] as f32 - w[1]?[0] as f32).abs()))
            .collect();
        d.iter().sum::<f32>() / d.len().max(1) as f32
    }

    #[test]
    fn wall_tiles_keep_the_colour_at_each_height_and_finer_tiles_keep_more_detail() {
        let coarse = striped_wall(0.25);
        let fine = striped_wall(0.06);
        assert!(coarse.iter().flatten().count() >= 8, "coarse tiles filled");
        assert!(fine.iter().flatten().count() >= 40, "fine tiles filled");
        // limit set before: the 6 cm tiles keep at least twice the contrast of the 25 cm tiles (the stripes are 15 cm)
        let (cc, cf) = (contrast(&coarse), contrast(&fine));
        println!("wall tile contrast: fine {cf:.1}, coarse {cc:.1}");
        assert!(
            cf >= 2.0 * cc && cf > 80.0,
            "contrast fine {cf} coarse {cc}"
        );
        // trees, poles, signs and cars keep their tiles too (limit set before: the same contrast as the wall, above 80); ground has none
        for class in [5u8, 7, 8, 13] {
            let t = striped_wall_of(0.06, class);
            let c = contrast(&t);
            println!("class {class} tile contrast {c:.1}");
            assert!(
                t.iter().flatten().count() >= 40 && c > 80.0,
                "class {class}: {c}"
            );
        }
        assert!(
            striped_wall_of(0.06, 0).iter().flatten().count() == 0,
            "ground has no tiles"
        );
        assert!(
            striped_wall_of(0.06, 11).iter().flatten().count() == 0,
            "people have no tiles"
        );
        // a ground cell has no wall tiles, and a cell nobody saw neither
        assert!(Grid::new(16, 0.25, 1.5).wall_tiles_of((0, 0)).is_empty());
    }

    /// A house wall along the street (x = 3.5 m, 3 m high, seen from the rider at a grazing angle through the 266 px depth map).
    /// Share of the wall's footprint cells (z 5..15 m) that the memory holds as a standing building cell.
    fn side_wall_coverage(cell: f32) -> f32 {
        let (w, h, hfov) = (266usize, 266usize, 70.0f64);
        let f = (w as f64 / 2.0) / (hfov / 2.0).to_radians().tan();
        let (xw, cam_h) = (3.5f64, 1.4f64);
        let (mut z, mut lab) = (vec![0.0f32; w * h], vec![0u8; w * h]);
        for v in 0..h {
            let dy = -((v as f64 + 0.5) - h as f64 / 2.0) / f; // up per forward metre
            for u in 0..w {
                let dx = ((u as f64 + 0.5) - w as f64 / 2.0) / f; // right per forward metre
                                                                  // the ray reaches x = xw at forward distance xw / dx; the wall stands from the ground to 3 m
                let zz = if dx > 1e-6 { xw / dx } else { f64::INFINITY };
                let y = dy * zz; // height relative to the camera
                if zz.is_finite() && zz < 40.0 && y > -cam_h && y < 3.0 - cam_h {
                    z[v * w + u] = zz as f32;
                    lab[v * w + u] = 2;
                } else if dy < 0.0 {
                    z[v * w + u] = (-cam_h / dy) as f32; // the road
                    lab[v * w + u] = 0;
                } else {
                    z[v * w + u] = f32::NAN;
                    lab[v * w + u] = 10; // sky
                }
            }
        }
        let n = ((40.0 / cell) as usize).min(400);
        let mut g = Grid::new(n, cell, cam_h as f32);
        g.integrate(
            &Depth { w, h, z },
            &lab,
            (w, h),
            hfov,
            (w as f64, h as f64),
            &I,
            &[0.0, 0.0, 0.0],
            1.0,
        );
        let seen = g.seen_cells(0.0, 10.0, 20.0);
        let (mut want, mut have) = (0usize, 0usize);
        let steps = ((10.0 / cell) as usize).max(1);
        for k in 0..steps {
            let zc = 5.0 + (k as f32 + 0.5) * cell;
            want += 1;
            if seen.iter().any(|&(x, zz, c)| {
                (x - xw as f32).abs() <= cell
                    && (zz - zc).abs() <= cell * 0.5
                    && matches!(c.class, 2..=4)
                    && c.height >= 0.6
            }) {
                have += 1;
            }
        }
        have as f32 / want as f32
    }

    #[test]
    fn a_wall_along_the_street_is_not_full_of_holes_at_any_cell_size() {
        for cell in [0.25f32, 0.12, 0.06] {
            let c = side_wall_coverage(cell);
            println!(
                "side wall coverage at {} cm: {:.0} %",
                cell * 100.0,
                c * 100.0
            );
            assert!(c >= 0.9, "wall coverage {c} at cell {cell}");
        }
    }

    #[test]
    fn the_tile_budget_goes_to_the_near_cells() {
        // 1000 far cells then 10 near cells, 50 patches each, budget 3000: the old far-first order gave all of it to the far cells
        let wants = vec![50usize; 1010];
        let ok = tile_budget(&wants, 3000);
        assert!(
            ok[1000..].iter().all(|&b| b),
            "the ten nearest cells are tiled"
        );
        assert_eq!(ok.iter().filter(|&&b| b).count(), 60);
        assert!(!ok[0], "the farthest is not");
        assert!(tile_budget(&wants, 1_000_000).iter().all(|&b| b));
    }

    #[test]
    fn tile_bands_merge_small_tiles_and_equal_runs() {
        // 83 tiles (10 m at 12 cm) in 15 cm stripes of red and blue: with no grouping every stripe is a band
        let stripes: Vec<Option<[u8; 3]>> = (0..83)
            .map(|k| {
                Some(if (k / 2) % 2 == 0 {
                    [255, 0, 0]
                } else {
                    [0, 0, 255]
                })
            })
            .collect();
        let fine = tile_bands(&stripes, [9, 9, 9], 83, 1);
        assert!(fine.len() >= 40, "{}", fine.len());
        // grouped 4 at a time (tiles of 12 cm drawn under 2 px): fewer bands, each tile still covered once and in order
        let coarse = tile_bands(&stripes, [9, 9, 9], 83, 4);
        assert!(coarse.len() <= 21, "{}", coarse.len());
        assert_eq!(coarse[0].0, 0);
        assert_eq!(coarse.last().unwrap().1, 83);
        assert!(coarse.windows(2).all(|w| w[0].1 == w[1].0));
        // a uniform column is one band; unseen tiles take the cell's colour
        assert_eq!(
            tile_bands(&[Some([50, 60, 70]); 40], [0; 3], 40, 1).len(),
            1
        );
        let unseen = tile_bands(&[None; 40], [200, 100, 50], 40, 3);
        assert_eq!(unseen, vec![(0, 40, [200, 100, 50])]);
    }
}
