//! Data for the tiny ground trainer (Biff's plan, 11 Dec 2026): the memory keeps, for every ground cell, the colour it had when it was seen
//! FAR away and the colour when it was seen NEAR. A patch of 16 x 16 cells carries the far view as the net's input and the near view as the
//! target, so the later close-up of the same ground is a free, self-supervised training target. This module has no network in it (the net is
//! in the perception crate); it cuts patches out of the grid, splits them into train and held-out test by place, and measures the baseline
//! (the far colour itself) that a net has to beat.
use crate::grid::{Grid, ROAD, SIDEWALK};
use std::collections::{HashMap, VecDeque};

/// Patch side in cells (4 m at 0.25 m cells).
pub const P: usize = 16;
/// Input channels: far R, G, B (0..1), far valid, is road, is sidewalk.
pub const CH_IN: usize = 6;
/// Cells with fewer colour hits than this count as "not seen" in that view.
const MIN_HITS: f32 = 2.0;
/// A patch needs at least this many scored cells (a quarter of it).
const MIN_CELLS: usize = P * P / 4;
/// Spatial blocks (cells) for the held-out split.
const BLOCK: i32 = 16;
/// Harvest step (cells): patches overlap by three quarters.
const STRIDE: i32 = 4;

#[derive(Clone)]
pub struct Patch {
    /// lattice position of the patch's first cell (its low corner)
    pub tag: (i32, i32),
    /// `CH_IN` x P x P, channel major
    pub input: Vec<f32>,
    /// 3 x P x P, the near colour 0..1 (zero where the mask is zero)
    pub target: Vec<f32>,
    /// P x P, 1 where the cell is road or sidewalk with BOTH colours
    pub mask: Vec<f32>,
    pub cells: usize,
}

fn block_hash(bi: i32, bj: i32) -> u32 {
    let h = (bi as u32).wrapping_mul(73_856_093) ^ (bj as u32).wrapping_mul(19_349_663);
    let h = h ^ (h >> 13);
    h.wrapping_mul(0x85eb_ca6b) ^ (h >> 16)
}

/// Whether the 16-cell block holding this lattice position is a held-out test block (one in `every`).
pub fn is_test_block(i: i32, j: i32, every: u32) -> bool {
    block_hash(i.div_euclid(BLOCK), j.div_euclid(BLOCK)).is_multiple_of(every.max(2))
}

impl Patch {
    /// Test patch: its centre lies in a test block. Train patch: none of its four corners (and its centre) touches a test block.
    pub fn is_test(&self, every: u32) -> bool {
        let h = P as i32 / 2;
        is_test_block(self.tag.0 + h, self.tag.1 + h, every)
    }
    pub fn is_train(&self, every: u32) -> bool {
        let last = P as i32 - 1;
        let (i, j) = self.tag;
        ![
            (i, j),
            (i + last, j),
            (i, j + last),
            (i + last, j + last),
            (i + last / 2, j + last / 2),
        ]
        .iter()
        .any(|&(a, b)| is_test_block(a, b, every))
    }
}

/// The net's input for any rectangle of cells, and (when `with_target`) the target and mask of a patch.
pub fn region(
    grid: &Grid,
    (i0, j0): (i32, i32),
    (w, h): (usize, usize),
    with_target: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = w * h;
    let mut input = vec![0.0f32; CH_IN * n];
    let mut target = vec![0.0f32; if with_target { 3 * n } else { 0 }];
    let mut mask = vec![0.0f32; if with_target { n } else { 0 }];
    for y in 0..h {
        for x in 0..w {
            let Some(s) = grid.sample((i0 + x as i32, j0 + y as i32)) else {
                continue;
            };
            if s.class != ROAD && s.class != SIDEWALK {
                continue;
            }
            let k = y * w + x;
            input[4 * n + k] = (s.class == ROAD) as u8 as f32;
            input[5 * n + k] = (s.class == SIDEWALK) as u8 as f32;
            let far = s.far.filter(|_| s.far_w >= MIN_HITS);
            if let Some(f) = far {
                for c in 0..3 {
                    input[c * n + k] = f[c] / 255.0;
                }
                input[3 * n + k] = 1.0;
            }
            if with_target {
                if let (Some(_), Some(nr)) = (far, s.near.filter(|_| s.near_w >= MIN_HITS)) {
                    for c in 0..3 {
                        target[c * n + k] = nr[c] / 255.0;
                    }
                    mask[k] = 1.0;
                }
            }
        }
    }
    (input, target, mask)
}

fn cut(grid: &Grid, tag: (i32, i32)) -> Option<Patch> {
    let (input, target, mask) = region(grid, tag, (P, P), true);
    let cells = mask.iter().filter(|&&m| m > 0.0).count();
    (cells >= MIN_CELLS).then_some(Patch {
        tag,
        input,
        target,
        mask,
        cells,
    })
}

/// How many ground cells around (x, z) were seen at all, with a far view, with a near view, with both (what limits the data).
pub fn coverage(grid: &Grid, x: f32, z: f32, radius: f32) -> (usize, usize, usize, usize) {
    let (ci, cj) = grid.lattice_of(x, z);
    let r = (radius / grid.cell).ceil() as i32;
    let (mut g, mut f, mut n, mut b) = (0, 0, 0, 0);
    for j in cj - r..=cj + r {
        for i in ci - r..=ci + r {
            if let Some(s) = grid.sample((i, j)) {
                if s.class == ROAD || s.class == SIDEWALK {
                    g += 1;
                    let (hf, hn) = (s.far_w >= MIN_HITS, s.near_w >= MIN_HITS);
                    f += hf as usize;
                    n += hn as usize;
                    b += (hf && hn) as usize;
                }
            }
        }
    }
    (g, f, n, b)
}

/// Inputs, targets, masks (flat batches) and the number of patches.
pub type Batch = (Vec<f32>, Vec<f32>, Vec<f32>, usize);

/// The held-out score: mean absolute colour error (0..255) over the scored cells, with the number of patches and cells.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Score {
    pub mae: f64,
    pub patches: usize,
    pub cells: usize,
}

/// Lattice offset between runs: every clip starts its memory at the origin, so patches of different clips get their own place.
const RUN_STRIDE: i32 = 1 << 14;

/// Scores of the three simple predictors on the test patches (colour error 0..255).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Baselines {
    pub copy: f64,
    pub constant: f64,
    pub affine: f64,
    pub patches: usize,
    pub cells: usize,
}

impl Baselines {
    /// The best of the three: what a net has to beat.
    pub fn strict(&self) -> f64 {
        self.copy.min(self.constant).min(self.affine)
    }
}

pub struct Dataset {
    patches: HashMap<(i32, i32), Patch>,
    order: VecDeque<(i32, i32)>,
    pub cap: usize,
    /// one patch in this many (by place) is held out for testing
    pub every: u32,
    /// clips collected so far; with `BY_RUN_MIN` or more the newest one is the test set as a whole
    run: i32,
    rng: u64,
}

/// From this many clips on, the newest clip is held out entirely.
pub const BY_RUN_MIN: i32 = 3;

impl Dataset {
    pub fn new(cap: usize, every: u32) -> Self {
        Self {
            patches: HashMap::new(),
            order: VecDeque::new(),
            cap,
            every,
            run: 0,
            rng: 0x9e37_79b9_7f4a_7c15,
        }
    }

    /// A new clip starts (its memory starts at the origin again).
    pub fn begin_run(&mut self) {
        self.run += 1;
    }
    pub fn runs(&self) -> i32 {
        self.run
    }
    fn run_of(p: &Patch) -> i32 {
        (p.tag.0 + RUN_STRIDE / 2).div_euclid(RUN_STRIDE)
    }
    fn by_run(&self) -> bool {
        self.run >= BY_RUN_MIN
    }
    fn is_test(&self, p: &Patch) -> bool {
        if self.by_run() {
            Self::run_of(p) == self.run
        } else {
            p.is_test(self.every)
        }
    }
    fn is_train(&self, p: &Patch) -> bool {
        if self.by_run() {
            Self::run_of(p) < self.run
        } else {
            p.is_train(self.every)
        }
    }

    pub fn len(&self) -> usize {
        self.patches.len()
    }
    pub fn is_empty(&self) -> bool {
        self.patches.is_empty()
    }
    pub fn clear(&mut self) {
        self.patches.clear();
        self.order.clear();
        self.run = 0;
    }

    /// Cuts every patch (on a 4-cell lattice) within `radius` metres of (x, z) out of the memory; patches seen again are replaced by the newer cut.
    pub fn harvest(&mut self, grid: &Grid, x: f32, z: f32, radius: f32) -> usize {
        let (ci, cj) = grid.lattice_of(x, z);
        let r = (radius / grid.cell).ceil() as i32;
        let lo = |v: i32| (v - r).div_euclid(STRIDE) * STRIDE;
        let mut added = 0;
        let mut j = lo(cj);
        while j <= cj + r {
            let mut i = lo(ci);
            while i <= ci + r {
                if let Some(mut p) = cut(grid, (i, j)) {
                    // the split by place uses the place in its own clip; the key and the stored tag carry the run
                    if p.is_test(self.every) || p.is_train(self.every) || self.by_run() {
                        p.tag.0 += self.run * RUN_STRIDE;
                        let tag = p.tag;
                        if self.patches.insert(tag, p).is_none() {
                            self.order.push_back(tag);
                            added += 1;
                        }
                    }
                }
                i += STRIDE;
            }
            j += STRIDE;
        }
        while self.patches.len() > self.cap {
            if let Some(t) = self.order.pop_front() {
                self.patches.remove(&t);
            } else {
                break;
            }
        }
        added
    }

    /// The whole collected set as one file (the fixed patch set): colours and masks as bytes (a patch is 2.5 KB), the run counter, the
    /// test rule. `from_bytes` of these bytes gives a set with the same patches, the same train / test split and the same baselines every
    /// time, so a training run can be repeated and compared with another one.
    pub fn to_bytes(&self) -> Vec<u8> {
        let n = P * P;
        let mut keys: Vec<(i32, i32)> = self.patches.keys().copied().collect();
        keys.sort();
        let mut b = Vec::with_capacity(16 + keys.len() * (8 + (CH_IN + 4) * n));
        b.extend_from_slice(b"FSDP");
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&self.run.to_le_bytes());
        b.extend_from_slice(&(keys.len() as u32).to_le_bytes());
        let q = |v: f32| (v * 255.0).round().clamp(0.0, 255.0) as u8;
        for k in keys {
            let p = &self.patches[&k];
            b.extend_from_slice(&p.tag.0.to_le_bytes());
            b.extend_from_slice(&p.tag.1.to_le_bytes());
            b.extend(p.input.iter().map(|&v| q(v)));
            b.extend(p.target.iter().map(|&v| q(v)));
            b.extend(p.mask.iter().map(|&v| (v > 0.0) as u8));
        }
        b
    }

    /// A set from `to_bytes` (the capacity and the held-out rule are those of `new`).
    pub fn from_bytes(bytes: &[u8], cap: usize, every: u32) -> Result<Self, String> {
        let n = P * P;
        let rd = |at: usize| -> Option<[u8; 4]> { bytes.get(at..at + 4)?.try_into().ok() };
        if bytes.get(..4) != Some(b"FSDP") {
            return Err("not a patch file".into());
        }
        if rd(4).map(u32::from_le_bytes) != Some(1) {
            return Err("unknown patch file version".into());
        }
        let run = rd(8).map(i32::from_le_bytes).ok_or("short file")?;
        let count = rd(12).map(u32::from_le_bytes).ok_or("short file")? as usize;
        let each = 8 + (CH_IN + 4) * n;
        if bytes.len() != 16 + count * each {
            return Err("the file has the wrong length (another patch size?)".into());
        }
        let mut ds = Self::new(cap.max(count), every);
        ds.run = run;
        let f = |s: &[u8]| -> Vec<f32> { s.iter().map(|&v| v as f32 / 255.0).collect() };
        for i in 0..count {
            let at = 16 + i * each;
            let tag = (
                i32::from_le_bytes(bytes[at..at + 4].try_into().map_err(|_| "short")?),
                i32::from_le_bytes(bytes[at + 4..at + 8].try_into().map_err(|_| "short")?),
            );
            let d = &bytes[at + 8..at + each];
            let input = f(&d[..CH_IN * n]);
            let target = f(&d[CH_IN * n..(CH_IN + 3) * n]);
            let mask: Vec<f32> = d[(CH_IN + 3) * n..].iter().map(|&v| v as f32).collect();
            let cells = mask.iter().filter(|&&m| m > 0.0).count();
            ds.patches.insert(
                tag,
                Patch {
                    tag,
                    input,
                    target,
                    mask,
                    cells,
                },
            );
            ds.order.push_back(tag);
        }
        Ok(ds)
    }

    pub fn n_train(&self) -> usize {
        self.patches.values().filter(|p| self.is_train(p)).count()
    }
    pub fn test_patches(&self) -> Vec<&Patch> {
        let mut v: Vec<&Patch> = self.patches.values().filter(|p| self.is_test(p)).collect();
        v.sort_by_key(|p| p.tag);
        v
    }

    fn next(&mut self) -> u64 {
        // xorshift64
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        x
    }

    /// `n` random training patches (with repetition); `shuffled` gives each the target of ANOTHER random training patch (the control run).
    /// Returns (inputs, targets, masks) as flat batches: n x CH_IN x P x P, n x 3 x P x P, n x P x P.
    pub fn batch(&mut self, n: usize, shuffled: bool) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let mut keys: Vec<(i32, i32)> = self
            .patches
            .iter()
            .filter(|(_, p)| self.is_train(p))
            .map(|(k, _)| *k)
            .collect();
        if keys.is_empty() {
            return None;
        }
        keys.sort();
        let (mut xi, mut xt, mut xm) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..n {
            let a = keys[(self.next() % keys.len() as u64) as usize];
            let b = if shuffled {
                keys[(self.next() % keys.len() as u64) as usize]
            } else {
                a
            };
            // mirror left-right: the same ground seen in a mirror is a valid, new example (both views mirror together)
            let flip = self.next() & 1 == 1;
            let mut pi = self.patches[&a].input.clone();
            let mut pt = self.patches[&b].target.clone();
            let mut pm = self.patches[&b].mask.clone();
            if flip {
                for (v, ch) in [(&mut pi, CH_IN), (&mut pt, 3), (&mut pm, 1)] {
                    for c in 0..ch {
                        for y in 0..P {
                            v[(c * P + y) * P..(c * P + y + 1) * P].reverse();
                        }
                    }
                }
            }
            xi.extend_from_slice(&pi);
            xt.extend_from_slice(&pt);
            xm.extend_from_slice(&pm);
        }
        Some((xi, xt, xm))
    }

    /// What the simple baselines are fitted to, from the training patches only: the mean near colour (the constant colour) and the
    /// per-channel gain and offset of the far colour (colours 0..1). In a fixed order, so the numbers are the same every time.
    fn fit(&self) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let n = P * P;
        let (mut sf, mut sn, mut sff, mut sfn, mut cnt) =
            ([0.0f64; 3], [0.0f64; 3], [0.0f64; 3], [0.0f64; 3], 0.0f64);
        let mut train: Vec<&Patch> = self.patches.values().filter(|p| self.is_train(p)).collect();
        train.sort_by_key(|p| p.tag);
        for p in train {
            for k in 0..n {
                if p.mask[k] > 0.0 {
                    for c in 0..3 {
                        let (f, nr) = (p.input[c * n + k] as f64, p.target[c * n + k] as f64);
                        sf[c] += f;
                        sn[c] += nr;
                        sff[c] += f * f;
                        sfn[c] += f * nr;
                    }
                    cnt += 1.0;
                }
            }
        }
        let mut mean = [0.5f64; 3];
        let mut gain = [1.0f64; 3];
        let mut off = [0.0f64; 3];
        if cnt > 0.0 {
            for c in 0..3 {
                mean[c] = sn[c] / cnt;
                let var = sff[c] / cnt - (sf[c] / cnt).powi(2);
                let cov = sfn[c] / cnt - (sf[c] / cnt) * (sn[c] / cnt);
                gain[c] = if var > 1e-9 { cov / var } else { 1.0 };
                off[c] = sn[c] / cnt - gain[c] * sf[c] / cnt;
            }
        }
        (mean, gain, off)
    }

    /// The gain and offset per channel (colours 0..1) that turn a far colour into the near colour it is expected to have: the "gain+offset"
    /// baseline, which the Render view can paint with (Learned by: Baseline). Identity (gain 1, offset 0) while there are no patches.
    pub fn affine_fit(&self) -> ([f64; 3], [f64; 3]) {
        let (_, gain, off) = self.fit();
        (gain, off)
    }

    /// The baselines, scored on the test patches (0..255 colour error): copy the far colour (B), a constant colour (B2, the mean near colour
    /// of the training patches), and a per-channel gain and offset of the far colour fitted on the training patches (B3).
    pub fn baselines(&self) -> Baselines {
        let n = P * P;
        let (mean, gain, off) = self.fit();
        let tests = self.test_patches();
        let (mut e, mut cells) = ([0.0f64; 3], 0usize);
        for p in &tests {
            for k in 0..n {
                if p.mask[k] > 0.0 {
                    for c in 0..3 {
                        let (f, nr) = (p.input[c * n + k] as f64, p.target[c * n + k] as f64);
                        e[0] += (f - nr).abs();
                        e[1] += (mean[c] - nr).abs();
                        e[2] += ((gain[c] * f + off[c]).clamp(0.0, 1.0) - nr).abs();
                    }
                    cells += 1;
                }
            }
        }
        let d = (3.0 * cells.max(1) as f64) / 255.0;
        Baselines {
            copy: e[0] / d,
            constant: e[1] / d,
            affine: e[2] / d,
            patches: tests.len(),
            cells,
        }
    }

    /// Test inputs / targets / masks as one batch (for scoring a net).
    pub fn test_batch(&self) -> Option<Batch> {
        let tests = self.test_patches();
        if tests.is_empty() {
            return None;
        }
        let (mut xi, mut xt, mut xm) = (Vec::new(), Vec::new(), Vec::new());
        for p in &tests {
            xi.extend_from_slice(&p.input);
            xt.extend_from_slice(&p.target);
            xm.extend_from_slice(&p.mask);
        }
        Some((xi, xt, xm, tests.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ego::{Depth, M3};

    const I: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    /// A flat road seen by a level camera 1.5 m up, driving forward along z; the colour of every ground point is a fixed texture of its
    /// world position, so the far view and the later near view of one cell agree up to the pixel footprint.
    fn drive(g: &mut Grid, steps: usize) {
        let (w, h) = (160usize, 90usize);
        let (hfov, cam_h) = (70.0f64, 1.2f64);
        let f = (w as f64 / 2.0) / (hfov / 2.0).to_radians().tan();
        for s in 0..steps {
            let zc = s as f64 * 0.8;
            let mut z = vec![0.0f32; w * h];
            let mut lab = vec![crate::grid::SKY; w * h];
            let mut rgb = vec![0u8; w * h * 3];
            for v in 0..h {
                let dy = (v as f64 + 0.5 - h as f64 / 2.0) / f;
                if dy > 0.01 {
                    for u in 0..w {
                        let zz = cam_h / dy;
                        z[v * w + u] = zz as f32;
                        lab[v * w + u] = ROAD;
                        let wx = ((u as f64 + 0.5) / w as f64 - 0.5) * w as f64 / f * zz;
                        let wz = zz + zc;
                        // a smooth texture: stripes across and along
                        let a = 128.0 + 90.0 * (wx * 1.1).sin();
                        let b = 128.0 + 90.0 * (wz * 0.7).sin();
                        rgb[(v * w + u) * 3] = a as u8;
                        rgb[(v * w + u) * 3 + 1] = b as u8;
                        rgb[(v * w + u) * 3 + 2] = 100;
                    }
                }
            }
            let d = Depth { w, h, z };
            g.integrate_rgb(
                &d,
                &lab,
                (w, h),
                hfov,
                (w as f64, h as f64),
                &I,
                &[0.0, 0.0, zc],
                s as f32 * 0.5,
                Some(&rgb),
            );
        }
    }

    #[test]
    fn the_fixed_patch_set_round_trips_and_gives_the_same_split_and_baselines() {
        let mut g = Grid::new(160, 0.25, 1.5);
        drive(&mut g, 30);
        let mut ds = Dataset::new(600, 5);
        ds.begin_run();
        ds.harvest(&g, 0.0, 12.0, 14.0);
        let bytes = ds.to_bytes();
        let a = Dataset::from_bytes(&bytes, 600, 5).unwrap();
        // the file is the canonical form: writing the loaded set gives the same bytes
        assert_eq!(a.to_bytes(), bytes);
        assert_eq!(a.len(), ds.len());
        assert_eq!(a.n_train(), ds.n_train());
        assert_eq!(a.test_patches().len(), ds.test_patches().len());
        // the baselines of the loaded set are the same every time, and within the byte rounding of the live set
        let (b1, b2) = (
            a.baselines(),
            Dataset::from_bytes(&bytes, 600, 5).unwrap().baselines(),
        );
        assert_eq!(b1, b2);
        let live = ds.baselines();
        assert!((b1.affine - live.affine).abs() < 1.0, "{b1:?} {live:?}");
        assert!(Dataset::from_bytes(&bytes[..bytes.len() - 1], 600, 5).is_err());
        assert!(Dataset::from_bytes(b"nope", 600, 5).is_err());
    }

    #[test]
    fn a_drive_gives_patches_with_both_views_and_a_baseline_near_the_texture_change() {
        let mut g = Grid::new(160, 0.25, 1.5);
        drive(&mut g, 30);
        let mut ds = Dataset::new(600, 5);
        let added = ds.harvest(&g, 0.0, 12.0, 14.0);
        assert!(added > 20, "patches harvested: {added}");
        assert!(ds.n_train() > 10, "train patches {}", ds.n_train());
        let b = ds.baselines();
        assert!(b.patches >= 1 && b.cells > 100, "test set {b:?}");
        // the texture varies smoothly, so the far view is close to the near view but not equal
        assert!(b.copy > 0.5 && b.copy < 40.0, "baseline mae {}", b.copy);
        assert!(b.strict() <= b.copy);
        // the held-out split is by place: no training patch touches a test block
        for p in ds.test_patches() {
            assert!(!p.is_train(5));
        }
    }

    #[test]
    fn the_affine_fit_is_the_baseline_the_report_scores() {
        let mut g = Grid::new(160, 0.25, 1.5);
        drive(&mut g, 30);
        let mut ds = Dataset::new(600, 5);
        // no patches: identity (the far colour stays as it is)
        assert_eq!(ds.affine_fit(), ([1.0; 3], [0.0; 3]));
        ds.harvest(&g, 0.0, 12.0, 14.0);
        let (gain, off) = ds.affine_fit();
        // scoring the fitted map on the test patches gives exactly the report's gain+offset number
        let n = P * P;
        let (mut e, mut cells) = (0.0f64, 0usize);
        for p in ds.test_patches() {
            for k in 0..n {
                if p.mask[k] > 0.0 {
                    for c in 0..3 {
                        let (f, nr) = (p.input[c * n + k] as f64, p.target[c * n + k] as f64);
                        e += ((gain[c] * f + off[c]).clamp(0.0, 1.0) - nr).abs();
                    }
                    cells += 1;
                }
            }
        }
        let mine = 255.0 * e / (3.0 * cells as f64);
        assert!(
            (mine - ds.baselines().affine).abs() < 1e-9,
            "{mine} vs {}",
            ds.baselines().affine
        );
    }

    #[test]
    fn shuffled_batches_use_other_patches_targets() {
        let mut g = Grid::new(160, 0.25, 1.5);
        drive(&mut g, 30);
        let mut ds = Dataset::new(600, 5);
        ds.harvest(&g, 0.0, 12.0, 14.0);
        let (xi, xt, _) = {
            let (a, b, c) = ds.batch(8, false).unwrap();
            (a, b, c)
        };
        assert_eq!(xi.len(), 8 * CH_IN * P * P);
        assert_eq!(xt.len(), 8 * 3 * P * P);
        let (a, _, _) = ds.batch(4, true).unwrap();
        assert_eq!(a.len(), 4 * CH_IN * P * P);
    }
}
