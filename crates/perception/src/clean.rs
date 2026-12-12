//! The cleaning network (Development, "Cleaning network"): learns to turn the patch render (the earlier pictures' patches seen from where
//! the camera is now, with holes and streaks) into the picture the camera really took there.
//!
//! Data: every picture the Render view integrates (with at least three earlier pictures in the memory) gives one pair: the patch render
//! seen from the new pose, its depth and the real picture, `PAIR_W` pixels wide. Pairs collect over clips and videos for as long as the
//! page is open (a ring of `BUDGET_BYTES`).
//! Net: a residual stack of dilated 3x3 convolutions (receptive field 47 px, about 33k weights). Input per pixel: the render's colour (grey
//! where there is none), a hole mask and the inverse depth; output: the correction added to the render's colour. Training: random 64 x 64
//! crops (mirrored at random), masked L1 on the correction, on the graphics card when Compute allows it, else on the CPU.
//! Held-out: contiguous blocks of 20 pairs (one in five) are never trained on, nor are the pairs next to them. The report compares the
//! cleaned render with the raw render (what copying costs) and with another picture's truth (a net that ignored the render would score
//! the same against both).
//! Saving: the model is written to a file the user chose once (File System Access API) every N steps, at the end, and on request.
//! No file chosen or no such API = an error, never another place.
use crate::gpu_train::GpuNet;
use crate::{doc, el, err_text, get, now, set_class, settings, sleep, win};
use birdseye_core::convnet::{fast, param_count, Adam, Layer, Lcg, Loss};
use js_sys::Uint8Array;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement, HtmlInputElement};

/// Crop size (pixels) and batch of one training step.
const P: usize = 64;
const BATCH: usize = 8;
/// Input channels: colour (3), hole mask, inverse depth.
const CH_IN: usize = 5;
const WIDTH: usize = 24;
const DILATIONS: [usize; 8] = [1, 2, 4, 8, 4, 2, 1, 1];
const LR: f32 = 1e-3;
const NET_SEED: u64 = 0x00c1_ea17;
/// Memory for the pairs.
const BUDGET_BYTES: usize = 150 * 1024 * 1024;
/// A block of this many consecutive pairs is one unit of the split; one block in `SPLIT` is held out.
const BLOCK: u64 = 20;
const SPLIT: u64 = 5;
/// Pairs this close (in sequence) to a held-out pair are not trained on.
const GAP: u64 = 3;
/// Held-out crops scored at once.
const SCORE_CROPS: usize = 40;
const MAGIC: &[u8; 8] = b"FSDCLN1\n";
/// Pairs needed before training starts.
const MIN_TRAIN: usize = 16;

/// One pair, `w` x `h` pixels.
pub struct Sample {
    seq: u64,
    /// made from the two oldest pictures only (a long way from where they stood), not from all of them
    far: bool,
    w: usize,
    h: usize,
    /// RGBA, alpha 0 where no patch landed
    render: Vec<u8>,
    /// 255 / (1 + z / 8), 0 where there is no patch
    depth: Vec<u8>,
    /// RGB, what the camera saw
    truth: Vec<u8>,
}

struct Net {
    layers: Vec<Layer>,
    params: Vec<f32>,
    adam: Adam,
    steps: u64,
}

struct Clean {
    samples: VecDeque<Sample>,
    bytes: usize,
    seq: u64,
    net: Net,
    gpu: Option<Rc<GpuNet>>,
    rng: u64,
    loss: f32,
    ms_step: f64,
    report: String,
    saved: String,
    file: Option<JsValue>,
    file_name: String,
    running: bool,
    /// a run loop is alive (it clears this when it ends)
    alive: bool,
    note: String,
}

fn layers() -> Vec<Layer> {
    let mut chans = vec![CH_IN];
    chans.extend(std::iter::repeat_n(WIDTH, DILATIONS.len() - 1));
    chans.push(3);
    chans
        .windows(2)
        .zip(DILATIONS)
        .enumerate()
        .map(|(i, (c, dil))| Layer {
            cin: c[0],
            cout: c[1],
            relu: i + 1 < DILATIONS.len(),
            dil,
        })
        .collect()
}

impl Net {
    fn fresh() -> Self {
        let layers = layers();
        let mut rng = Lcg(NET_SEED);
        let mut params = Vec::with_capacity(param_count(&layers));
        let last = layers.len() - 1;
        for (i, l) in layers.iter().enumerate() {
            // the last layer starts small, so the net begins by changing the render very little
            let bound = 1.0 / ((l.cin * 9) as f32).sqrt() * if i == last { 0.1 } else { 1.0 };
            params.extend((0..l.weights() + l.cout).map(|_| rng.uniform() * bound));
        }
        let adam = Adam::new(params.len());
        Self {
            layers,
            params,
            adam,
            steps: 0,
        }
    }

    fn to_bytes(&self) -> Vec<u8> {
        let mut b = MAGIC.to_vec();
        b.extend((self.steps).to_le_bytes());
        b.extend((self.layers.len() as u32).to_le_bytes());
        for l in &self.layers {
            for v in [l.cin, l.cout, usize::from(l.relu), l.dil] {
                b.extend((v as u32).to_le_bytes());
            }
        }
        for p in &self.params {
            b.extend(p.to_le_bytes());
        }
        b
    }

    fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < 20 || &b[..8] != MAGIC {
            return Err("this is not a cleaning-network file".into());
        }
        let u32_at = |o: usize| -> Result<u32, String> {
            b.get(o..o + 4)
                .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                .ok_or_else(|| "the file ends too early".to_string())
        };
        let steps = u64::from_le_bytes(b[8..16].try_into().expect("8 bytes"));
        let n = u32_at(16)? as usize;
        let mut layers = Vec::new();
        let mut o = 20;
        for _ in 0..n.min(64) {
            layers.push(Layer {
                cin: u32_at(o)? as usize,
                cout: u32_at(o + 4)? as usize,
                relu: u32_at(o + 8)? != 0,
                dil: (u32_at(o + 12)? as usize).max(1),
            });
            o += 16;
        }
        let expect = layers_of_this_build();
        if layers.len() != expect.len()
            || layers
                .iter()
                .zip(&expect)
                .any(|(a, b)| (a.cin, a.cout, a.relu, a.dil) != (b.cin, b.cout, b.relu, b.dil))
        {
            return Err("the file has another network shape than this build's".into());
        }
        let count = param_count(&layers);
        if b.len() != o + count * 4 {
            return Err(format!(
                "the file holds {} bytes of weights, {} expected",
                b.len() - o,
                count * 4
            ));
        }
        let params: Vec<f32> = b[o..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if params.iter().any(|v| !v.is_finite()) {
            return Err("the file holds weights that are not numbers".into());
        }
        let adam = Adam::new(params.len());
        Ok(Self {
            layers,
            params,
            adam,
            steps,
        })
    }
}

fn layers_of_this_build() -> Vec<Layer> {
    layers()
}

thread_local! {
    static C: RefCell<Clean> = RefCell::new(Clean {
        samples: VecDeque::new(),
        bytes: 0,
        seq: 0,
        net: Net::fresh(),
        gpu: None,
        rng: 0x9e37_79b9_7f4a_7c15,
        loss: 0.0,
        ms_step: 0.0,
        report: String::new(),
        saved: String::new(),
        file: None,
        file_name: String::new(),
        running: false,
        alive: false,
        note: String::new(),
    });
    static GPU_BUSY: Cell<bool> = const { Cell::new(false) };
}

fn with<R>(f: impl FnOnce(&mut Clean) -> R) -> R {
    C.with(|c| f(&mut c.borrow_mut()))
}

/// The graphics card belongs to the cleaning trainer while it runs on it (the networks then run on the CPU).
pub(crate) fn gpu_reserved() -> bool {
    crate::webgpu() && (GPU_BUSY.with(Cell::get) || with(|c| c.running))
}

fn is_test(seq: u64) -> bool {
    (seq / BLOCK) % SPLIT == SPLIT - 1
}

fn near_test(seq: u64) -> bool {
    (seq.saturating_sub(GAP)..=seq + GAP).any(is_test)
}

/// Called by the Render view for every picture: keeps the pair for training. `w` x `h`, render RGBA, depth bytes, truth RGB.
pub fn add(w: usize, h: usize, render: &[u8], depth: &[u8], truth: &[u8], far: bool) {
    if h < P || w < P {
        return; // too small for a crop (a very wide picture); the Training pairs view still shows it
    }
    with(|c| {
        let seq = c.seq;
        c.seq += 1;
        c.bytes += w * h * 8;
        c.samples.push_back(Sample {
            seq,
            far,
            w,
            h,
            render: render.to_vec(),
            depth: depth.to_vec(),
            truth: truth.to_vec(),
        });
        while c.bytes > BUDGET_BYTES {
            if let Some(s) = c.samples.pop_front() {
                c.bytes -= s.w * s.h * 8;
            } else {
                break;
            }
        }
    });
    show_counts();
}

// ---------------------------------------------------------------------------------------------------------------------------------
// samples to tensors

fn base_of(s: &Sample, i: usize) -> ([f32; 3], bool) {
    if s.render[i * 4 + 3] > 0 {
        (
            [
                s.render[i * 4] as f32,
                s.render[i * 4 + 1] as f32,
                s.render[i * 4 + 2] as f32,
            ],
            true,
        )
    } else {
        ([128.0; 3], false)
    }
}

/// Writes the crop at (`cx`, `cy`) of `s` into slot `slot` of a batch (input: CH_IN x P x P, target: 3 x P x P), mirrored when `flip`.
fn put_crop(
    s: &Sample,
    (cx, cy): (usize, usize),
    flip: bool,
    slot: usize,
    x: &mut [f32],
    t: &mut [f32],
) {
    for yy in 0..P {
        for xx in 0..P {
            let sx = cx + if flip { P - 1 - xx } else { xx };
            let i = (cy + yy) * s.w + sx;
            let (base, has) = base_of(s, i);
            let o = yy * P + xx;
            for c in 0..3 {
                x[((slot * CH_IN + c) * P * P) + o] = base[c] / 255.0 - 0.5;
                t[((slot * 3 + c) * P * P) + o] = (s.truth[i * 3 + c] as f32 - base[c]) / 255.0;
            }
            x[((slot * CH_IN + 3) * P * P) + o] = if has { 1.0 } else { 0.0 };
            x[((slot * CH_IN + 4) * P * P) + o] = s.depth[i] as f32 / 255.0;
        }
    }
}

fn rand(state: &mut u64) -> u64 {
    // xorshift64*
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

/// The next training batch: random training pairs, random crops, mirrored at random. None while there are too few training pairs.
fn next_batch(c: &mut Clean) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let train: Vec<usize> = c
        .samples
        .iter()
        .enumerate()
        .filter(|(_, s)| !near_test(s.seq))
        .map(|(i, _)| i)
        .collect();
    if train.len() < MIN_TRAIN {
        return None;
    }
    let mut x = vec![0.0; BATCH * CH_IN * P * P];
    let mut t = vec![0.0; BATCH * 3 * P * P];
    for slot in 0..BATCH {
        let s = &c.samples[train[(rand(&mut c.rng) % train.len() as u64) as usize]];
        let cx = (rand(&mut c.rng) % (s.w - P + 1) as u64) as usize;
        let cy = (rand(&mut c.rng) % (s.h - P + 1) as u64) as usize;
        let flip = rand(&mut c.rng) & 1 == 1;
        put_crop(s, (cx, cy), flip, slot, &mut x, &mut t);
    }
    Some((x, t, vec![1.0; BATCH * P * P]))
}

// ---------------------------------------------------------------------------------------------------------------------------------
// scoring

struct Score {
    crops: usize,
    /// mean absolute colour error (0..255): raw render / cleaned render / cleaned render against another picture's truth
    raw: f64,
    cleaned: f64,
    other: f64,
    /// the same on pixels with no patch and with a patch
    raw_hole: f64,
    cleaned_hole: f64,
    raw_seen: f64,
    cleaned_seen: f64,
    hole_share: f64,
}

#[allow(clippy::needless_range_loop)]
/// Scores the weights `params` on up to `SCORE_CROPS` fixed crops of the held-out pairs (the same crops every time).
fn score(c: &Clean, params: &[f32], far: bool) -> Option<Score> {
    let test: Vec<&Sample> = c
        .samples
        .iter()
        .filter(|s| is_test(s.seq) && s.far == far)
        .collect();
    if test.len() < 4 {
        return None;
    }
    let n = SCORE_CROPS.min(test.len() * 2);
    let pick = |k: usize| -> (&Sample, (usize, usize)) {
        let s = test[(k * 7919) % test.len()];
        let mut st = 0x1234_5678_9abc_def0u64 ^ (s.seq.wrapping_mul(2654435761) + k as u64);
        let cx = (rand(&mut st) % (s.w - P + 1) as u64) as usize;
        let cy = (rand(&mut st) % (s.h - P + 1) as u64) as usize;
        (s, (cx, cy))
    };
    let mut preds: Vec<Vec<f32>> = Vec::new(); // per crop: 3 x P x P corrected colours (0..255)
    let mut truths: Vec<Vec<f32>> = Vec::new();
    let mut holes: Vec<Vec<bool>> = Vec::new();
    let mut raws: Vec<Vec<f32>> = Vec::new();
    let mut k0 = 0;
    while k0 < n {
        let b = 10.min(n - k0);
        let mut x = vec![0.0; b * CH_IN * P * P];
        let mut t = vec![0.0; b * 3 * P * P];
        for slot in 0..b {
            let (s, pos) = pick(k0 + slot);
            put_crop(s, pos, false, slot, &mut x, &mut t);
        }
        let y = fast::infer(&c.net.layers, params, &x, b, P);
        for slot in 0..b {
            let mut pr = vec![0.0; 3 * P * P];
            let mut tr = vec![0.0; 3 * P * P];
            let mut rw = vec![0.0; 3 * P * P];
            let mut hl = vec![false; P * P];
            for o in 0..P * P {
                hl[o] = x[(slot * CH_IN + 3) * P * P + o] < 0.5;
                for ch in 0..3 {
                    let base = (x[(slot * CH_IN + ch) * P * P + o] + 0.5) * 255.0;
                    let truth = base + t[(slot * 3 + ch) * P * P + o] * 255.0;
                    pr[ch * P * P + o] =
                        (base + y[(slot * 3 + ch) * P * P + o] * 255.0).clamp(0.0, 255.0);
                    tr[ch * P * P + o] = truth;
                    rw[ch * P * P + o] = base;
                }
            }
            preds.push(pr);
            truths.push(tr);
            raws.push(rw);
            holes.push(hl);
        }
        k0 += b;
    }
    let mut sc = Score {
        crops: n,
        raw: 0.0,
        cleaned: 0.0,
        other: 0.0,
        raw_hole: 0.0,
        cleaned_hole: 0.0,
        raw_seen: 0.0,
        cleaned_seen: 0.0,
        hole_share: 0.0,
    };
    let (mut total, mut nh, mut ns) = (0.0f64, 0.0f64, 0.0f64);
    for k in 0..n {
        let j = (k + 1) % n;
        for o in 0..P * P {
            let hole = holes[k][o];
            for ch in 0..3 {
                let i = ch * P * P + o;
                let (r, cl) = (
                    (raws[k][i] - truths[k][i]).abs() as f64,
                    (preds[k][i] - truths[k][i]).abs() as f64,
                );
                sc.raw += r;
                sc.cleaned += cl;
                sc.other += (preds[k][i] - truths[j][i]).abs() as f64;
                total += 1.0;
                if hole {
                    sc.raw_hole += r;
                    sc.cleaned_hole += cl;
                    nh += 1.0;
                } else {
                    sc.raw_seen += r;
                    sc.cleaned_seen += cl;
                    ns += 1.0;
                }
            }
        }
    }
    sc.raw /= total;
    sc.cleaned /= total;
    sc.other /= total;
    sc.hole_share = nh / total;
    if nh > 0.0 {
        sc.raw_hole /= nh;
        sc.cleaned_hole /= nh;
    }
    if ns > 0.0 {
        sc.raw_seen /= ns;
        sc.cleaned_seen /= ns;
    }
    Some(sc)
}

fn score_text(s: &Score) -> String {
    format!(
        "held-out ({} crops of 64 x 64): raw render {:.1} -> cleaned {:.1} (colour error 0..255, lower is better); \
         where the render had no patch ({:.0} % of pixels): {:.1} -> {:.1}; where it had one: {:.1} -> {:.1}; \
         cleaned against ANOTHER picture's truth {:.1} (should be clearly worse than {:.1})",
        s.crops,
        s.raw,
        s.cleaned,
        s.hole_share * 100.0,
        s.raw_hole,
        s.cleaned_hole,
        s.raw_seen,
        s.cleaned_seen,
        s.other,
        s.cleaned
    )
}

// ---------------------------------------------------------------------------------------------------------------------------------
// preview

/// The whole picture, padded to a square, through the net: returns the cleaned RGB (w x h x 3).
fn clean_whole(layers: &[Layer], params: &[f32], s: &Sample) -> Vec<u8> {
    let p = s.w.max(s.h);
    let mut x = vec![0.0f32; CH_IN * p * p];
    for yy in 0..s.h {
        for xx in 0..s.w {
            let i = yy * s.w + xx;
            let o = yy * p + xx;
            let (base, has) = base_of(s, i);
            for c in 0..3 {
                x[c * p * p + o] = base[c] / 255.0 - 0.5;
            }
            x[3 * p * p + o] = if has { 1.0 } else { 0.0 };
            x[4 * p * p + o] = s.depth[i] as f32 / 255.0;
        }
    }
    let y = fast::infer(layers, params, &x, 1, p);
    let mut out = vec![0u8; s.w * s.h * 3];
    for yy in 0..s.h {
        for xx in 0..s.w {
            let i = yy * s.w + xx;
            let (base, _) = base_of(s, i);
            for c in 0..3 {
                out[i * 3 + c] =
                    (base[c] + y[c * p * p + yy * p + xx] * 255.0).clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}


// ---------------------------------------------------------------------------------------------------------------------------------
// live use in the Render view (setting "cleanfill")

/// Width the net works at when it fills the Render view's gaps (the width of its training pairs).
const FILL_W: usize = 128;
/// Gaps are filled only this close (pixels at `FILL_W`) to something that was drawn: the net completes the picture, it does not invent a
/// world around it.
const FILL_REACH: usize = 10;
const SHIPPED: &str = "trained/fsd-cleaning-network.fsdclean";

thread_local! {
    static FILL_MS: Cell<f64> = const { Cell::new(0.0) };
    static LOADING: Cell<bool> = const { Cell::new(false) };
}

/// Milliseconds the last fill took (0 = none yet).
pub(crate) fn fill_ms() -> f64 {
    FILL_MS.with(Cell::get)
}

fn has_model() -> bool {
    with(|c| c.net.steps > 0)
}

/// Loads the model that ships with the page when no model is in memory (setting switched on). Errors are shown; nothing else is used.
pub(crate) fn ensure_model() {
    if has_model() || LOADING.with(Cell::get) {
        return;
    }
    LOADING.with(|l| l.set(true));
    wasm_bindgen_futures::spawn_local(async {
        let res = crate::fetch_bytes(SHIPPED).await;
        LOADING.with(|l| l.set(false));
        match res {
            Ok(b) => match Net::from_bytes(&b) {
                Ok(n) => {
                    let steps = n.steps;
                    with(|c| {
                        c.net = n;
                        c.gpu = None;
                    });
                    crate::status(
                        &format!("Cleaning network loaded (trained for {steps} steps)."),
                        false,
                    );
                    crate::render::redraw();
                }
                Err(e) => crate::status(&format!("The cleaning network file is not usable: {e}"), true),
            },
            Err(e) => crate::status(
                &format!("The cleaning network could not be downloaded: {}", err_text(&e)),
                true,
            ),
        }
    });
}

/// Fills the gaps of a software-rendered picture (`px` RGBA, alpha 0 = nothing drawn; `zb` the view distance of each pixel) with the
/// cleaning network's picture, close to what was drawn. Pixels that have a surface are never changed.
pub(crate) fn fill_gaps(px: &mut [u8], zb: &[f32], w: usize, h: usize) -> Result<(), String> {
    if !has_model() {
        ensure_model();
        return Err("The cleaning network is still loading, or has no model.".into());
    }
    let t0 = now();
    let (lw, lh) = (FILL_W, ((h * FILL_W) as f64 / w as f64).round().max(8.0) as usize);
    let mut s = Sample {
        seq: 0,
        far: false,
        w: lw,
        h: lh,
        render: vec![0; lw * lh * 4],
        depth: vec![0; lw * lh],
        truth: vec![],
    };
    let mut has = vec![false; lw * lh];
    for ly in 0..lh {
        for lx in 0..lw {
            let (x0, x1) = (lx * w / lw, ((lx + 1) * w / lw).max(lx * w / lw + 1).min(w));
            let (y0, y1) = (ly * h / lh, ((ly + 1) * h / lh).max(ly * h / lh + 1).min(h));
            let (mut n, mut tot, mut sum, mut zmin) = (0u32, 0u32, [0u32; 3], f32::INFINITY);
            for y in y0..y1 {
                for x in x0..x1 {
                    tot += 1;
                    let o = y * w + x;
                    if px[o * 4 + 3] > 0 {
                        n += 1;
                        for (c, t) in sum.iter_mut().enumerate() {
                            *t += px[o * 4 + c] as u32;
                        }
                        zmin = zmin.min(zb[o]);
                    }
                }
            }
            if n * 2 >= tot.max(1) {
                let i = ly * lw + lx;
                has[i] = true;
                for (c, t) in sum.iter().enumerate() {
                    s.render[i * 4 + c] = (t / n) as u8;
                }
                s.render[i * 4 + 3] = 255;
                s.depth[i] = (255.0 / (1.0 + zmin.max(0.0) / 8.0)) as u8;
            }
        }
    }
    let (layers, params) = with(|c| (c.net.layers.clone(), c.net.params.clone()));
    let out = clean_whole(&layers, &params, &s);
    // where gaps may be filled: within FILL_REACH low-resolution pixels of something drawn
    let mut near = has.clone();
    for _ in 0..FILL_REACH {
        let prev = near.clone();
        for ly in 0..lh {
            for lx in 0..lw {
                if prev[ly * lw + lx] {
                    continue;
                }
                let any = [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)].iter().any(|(dx, dy)| {
                    let (nx, ny) = (lx as i32 + dx, ly as i32 + dy);
                    nx >= 0 && ny >= 0 && (nx as usize) < lw && (ny as usize) < lh && prev[ny as usize * lw + nx as usize]
                });
                near[ly * lw + lx] = any;
            }
        }
    }
    for y in 0..h {
        let fy = ((y as f32 + 0.5) * lh as f32 / h as f32 - 0.5).clamp(0.0, (lh - 1) as f32);
        let (y0, ay) = (fy.floor() as usize, fy - fy.floor());
        let y1 = (y0 + 1).min(lh - 1);
        for x in 0..w {
            let o = y * w + x;
            if px[o * 4 + 3] > 0 {
                continue;
            }
            let fx = ((x as f32 + 0.5) * lw as f32 / w as f32 - 0.5).clamp(0.0, (lw - 1) as f32);
            let (x0, ax) = (fx.floor() as usize, fx - fx.floor());
            let x1 = (x0 + 1).min(lw - 1);
            if !near[(fy.round() as usize).min(lh - 1) * lw + (fx.round() as usize).min(lw - 1)] {
                continue;
            }
            for c in 0..3 {
                let v = |xx: usize, yy: usize| out[(yy * lw + xx) * 3 + c] as f32;
                let top = v(x0, y0) * (1.0 - ax) + v(x1, y0) * ax;
                let bot = v(x0, y1) * (1.0 - ax) + v(x1, y1) * ax;
                px[o * 4 + c] = (top * (1.0 - ay) + bot * ay) as u8;
            }
            px[o * 4 + 3] = 255;
        }
    }
    FILL_MS.with(|m| m.set(now() - t0));
    Ok(())
}

/// Draws render | cleaned | truth of the newest held-out pair and the newest training pair.
fn preview(c: &Clean, params: &[f32]) {
    let Some(cv) = doc()
        .get_element_by_id("clean-view")
        .and_then(|e| e.dyn_into::<HtmlCanvasElement>().ok())
    else {
        return;
    };
    // the first and the last held-out pair of each kind (near and far), and the newest training pair
    let mut rows: Vec<&Sample> = Vec::new();
    for far in [false, true] {
        let test: Vec<&Sample> = c
            .samples
            .iter()
            .filter(|s| is_test(s.seq) && s.far == far)
            .collect();
        if let (Some(a), Some(b)) = (test.first(), test.last()) {
            rows.push(a);
            if b.seq != a.seq {
                rows.push(b);
            }
        }
    }
    rows.extend(c.samples.iter().rev().find(|s| !near_test(s.seq)));
    let Some(first) = rows.first() else { return };
    let (w, h) = (first.w, first.h);
    cv.set_width((3 * w) as u32);
    cv.set_height((rows.len() * h) as u32);
    let Some(ctx) = cv
        .get_context("2d")
        .ok()
        .flatten()
        .and_then(|c| c.dyn_into::<CanvasRenderingContext2d>().ok())
    else {
        return;
    };
    for (n, s) in rows.iter().enumerate() {
        if s.w != w || s.h != h {
            continue;
        }
        let cleaned = clean_whole(&c.net.layers, params, s);
        let mut a = Vec::with_capacity(w * h * 4);
        let mut b = Vec::with_capacity(w * h * 4);
        let mut t = Vec::with_capacity(w * h * 4);
        for i in 0..w * h {
            let (base, _) = base_of(s, i);
            a.extend_from_slice(&[base[0] as u8, base[1] as u8, base[2] as u8, 255]);
            b.extend_from_slice(&[cleaned[i * 3], cleaned[i * 3 + 1], cleaned[i * 3 + 2], 255]);
            t.extend_from_slice(&[s.truth[i * 3], s.truth[i * 3 + 1], s.truth[i * 3 + 2], 255]);
        }
        for (k, px) in [a, b, t].iter().enumerate() {
            if let Ok(img) = crate::image_data(px, w as u32, h as u32) {
                let _ = ctx.put_image_data(&img, (k * w) as f64, (n * h) as f64);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// file (File System Access API)

async fn invoke(o: &JsValue, method: &str, args: &[JsValue]) -> Result<JsValue, String> {
    let r = crate::call(o, method, args).map_err(|e| err_text(&e))?;
    match r.dyn_into::<js_sys::Promise>() {
        Ok(p) => JsFuture::from(p).await.map_err(|e| err_text(&e)),
        Err(v) => Ok(v),
    }
}

/// Asks for the save file. Must run inside the click (the browser wants a user gesture for the picker).
fn choose_file() {
    let w: JsValue = win().into();
    if get(&w, "showSaveFilePicker").is_undefined() {
        set_note(
            "This browser cannot keep a file open for saving (no File System Access API). Use Chrome or Edge on a computer; the model is NOT saved anywhere else.",
        );
        return;
    }
    let opts = js_sys::Object::new();
    let _ = js_sys::Reflect::set(
        &opts,
        &"suggestedName".into(),
        &"fsd-cleaning-network.fsdclean".into(),
    );
    let p = match crate::call(&w, "showSaveFilePicker", &[opts.into()]) {
        Ok(p) => p,
        Err(e) => {
            set_note(&format!("The file chooser did not open: {}", err_text(&e)));
            return;
        }
    };
    wasm_bindgen_futures::spawn_local(async move {
        let Ok(promise) = p.dyn_into::<js_sys::Promise>() else {
            return;
        };
        match JsFuture::from(promise).await {
            Ok(h) => {
                let name = get(&h, "name").as_string().unwrap_or_default();
                with(|c| {
                    c.file = Some(h);
                    c.file_name = name.clone();
                });
                set_note(&format!("Saving to {name}."));
            }
            Err(e) => set_note(&format!("No save file chosen: {}", err_text(&e))),
        }
    });
}

async fn write_file(bytes: Vec<u8>) -> Result<String, String> {
    let (h, name) = with(|c| (c.file.clone(), c.file_name.clone()));
    let h = h.ok_or("no save file is chosen")?;
    let w = invoke(&h, "createWritable", &[]).await?;
    let arr = Uint8Array::from(bytes.as_slice());
    invoke(&w, "write", &[arr.into()]).await?;
    invoke(&w, "close", &[]).await?;
    Ok(name)
}

// ---------------------------------------------------------------------------------------------------------------------------------
// training

fn save_every() -> u64 {
    settings::get("cleansave").parse().unwrap_or(500)
}

async fn gpu_ready() -> Result<Rc<GpuNet>, String> {
    if let Some(g) = with(|c| c.gpu.clone()) {
        return Ok(g);
    }
    let (layers, params) = with(|c| (c.net.layers.clone(), c.net.params.clone()));
    let g = Rc::new(GpuNet::new(&layers, BATCH, P, &params).await?);
    with(|c| c.gpu = Some(g.clone()));
    Ok(g)
}

async fn gpu_pull(g: &Rc<GpuNet>) -> Result<(), String> {
    let flat = g.weights().await?;
    with(|c| {
        if c.gpu.as_ref().is_some_and(|x| Rc::ptr_eq(x, g)) && flat.len() == c.net.params.len() {
            c.net.params = flat;
        }
    });
    Ok(())
}

async fn one_step() -> Result<bool, String> {
    let Some((x, t, m)) = with(next_batch) else {
        return Ok(false);
    };
    let t0 = now();
    let loss = if crate::webgpu() {
        let g = gpu_ready().await?;
        GPU_BUSY.with(|b| b.set(true));
        let r = g.step((&x, &t, &m), Loss::L1, LR).await;
        GPU_BUSY.with(|b| b.set(false));
        r?
    } else {
        with(|c| {
            let n = &mut c.net;
            fast::train_step(
                &n.layers,
                &mut n.params,
                &mut n.adam,
                (&x, &t, &m),
                Loss::L1,
                LR,
                BATCH,
                P,
            )
        })
    };
    with(|c| {
        c.net.steps += 1;
        c.loss = if c.loss == 0.0 {
            loss
        } else {
            0.98 * c.loss + 0.02 * loss
        };
        let dt = now() - t0;
        c.ms_step = if c.ms_step == 0.0 {
            dt
        } else {
            0.95 * c.ms_step + 0.05 * dt
        };
    });
    Ok(true)
}

/// Brings the weights from the card, scores them, draws the preview, writes the file.
async fn checkpoint(reason: &str) -> Result<(), String> {
    if let Some(g) = with(|c| c.gpu.clone()) {
        gpu_pull(&g).await?;
    }
    let (near, far, bytes, steps) = with(|c| {
        let near = score(c, &c.net.params, false);
        let far = score(c, &c.net.params, true);
        preview(c, &c.net.params);
        (near, far, c.net.to_bytes(), c.net.steps)
    });
    let text = match (&near, &far) {
        (None, None) => {
            "no held-out score yet (needs at least 4 held-out pairs: about 85 pictures in all)"
                .to_string()
        }
        _ => [("near pairs", &near), ("far pairs", &far)]
            .iter()
            .filter_map(|(n, s)| s.as_ref().map(|s| format!("{n}: {}", score_text(s))))
            .collect::<Vec<_>>()
            .join("\n"),
    };
    with(|c| c.report = text);
    match write_file(bytes).await {
        Ok(name) => {
            let d = js_sys::Date::new_0();
            with(|c| {
                c.saved = format!(
                    "saved to {name} at {:02}:{:02}:{:02} (step {steps}, {reason})",
                    d.get_hours(),
                    d.get_minutes(),
                    d.get_seconds()
                )
            });
            Ok(())
        }
        Err(e) => Err(format!("THE MODEL WAS NOT SAVED: {e}")),
    }
}

async fn run() {
    if with(|c| std::mem::replace(&mut c.alive, true)) {
        return;
    }
    let mut last_ui = now();
    let mut last_save_step = with(|c| c.net.steps);
    let result: Result<(), String> = async {
        while with(|c| c.running) {
            if !one_step().await? {
                with(|c| {
                    let train = c.samples.iter().filter(|s| !near_test(s.seq)).count();
                    c.note = format!(
                        "Waiting for pairs: {train} of the {MIN_TRAIN} needed for training. Play a video in the Render view: it makes a pair per processed picture once three pictures are in the memory (a second, far pair from five), so a big depth network, which takes many seconds per picture, fills this slowly."
                    );
                });
                show_counts();
                sleep(1000).await;
                continue;
            }
            let steps = with(|c| c.net.steps);
            if steps - last_save_step >= save_every() {
                last_save_step = steps;
                checkpoint("every N steps").await?;
            }
            if now() - last_ui > 400.0 {
                last_ui = now();
                with(|c| c.note.clear());
                show_counts();
                // let the page breathe (the depth and segmentation passes, the buttons)
                sleep(0).await;
            }
        }
        Ok(())
    }
    .await;
    if let Err(e) = result {
        with(|c| {
            c.running = false;
            c.note = e.clone();
        });
        crate::status(&format!("Cleaning network stopped: {e}"), true);
    } else if let Err(e) = checkpoint("stopped").await {
        with(|c| c.note = e.clone());
        crate::status(&e, true);
    }
    with(|c| c.alive = false);
    set_button();
    show_counts();
}

fn start() {
    if with(|c| c.file.is_none()) {
        set_note(
            "Choose the save file first (Choose save file), so nothing the night trains is lost.",
        );
        return;
    }
    if with(|c| c.running) {
        return;
    }
    with(|c| c.running = true);
    set_button();
    wasm_bindgen_futures::spawn_local(run());
}

fn stop() {
    with(|c| c.running = false);
    set_button();
}

fn set_note(t: &str) {
    with(|c| c.note = t.to_string());
    show_counts();
}

/// Whether the cleaning network takes training steps now (the status bar's training icon reads this together with the ground trainer).
pub(crate) fn running() -> bool {
    C.with(|c| c.try_borrow().map(|c| c.running).unwrap_or(false))
}

fn set_button() {
    crate::update_sbar();
    let running = with(|c| c.running);
    el::<web_sys::HtmlElement>("clean-run").set_text_content(Some(if running {
        "Stop"
    } else {
        "Start training"
    }));
    set_class("clean-run", "btn-outline-primary", !running);
    set_class("clean-run", "btn-danger", running);
}

fn show_counts() {
    let t = with(|c| {
        let total = c.samples.len();
        let test = c.samples.iter().filter(|s| is_test(s.seq)).count();
        let train = c.samples.iter().filter(|s| !near_test(s.seq)).count();
        let mut s = format!(
            "{} pairs collected ({:.0} MB), {} for training, {} held out · {} · step {} · loss {:.4}{}\n",
            total,
            c.bytes as f64 / 1e6,
            train,
            test,
            if c.running {
                if crate::webgpu() { "training on the graphics card" } else { "training on the CPU" }
            } else {
                "not training"
            },
            c.net.steps,
            c.loss,
            if c.ms_step > 0.0 { format!(" · {:.0} ms per step", c.ms_step) } else { String::new() }
        );
        s += &if c.file.is_some() {
            format!(
                "save file: {} (every {} steps)\n",
                c.file_name,
                save_every()
            )
        } else {
            "save file: none chosen\n".to_string()
        };
        if !c.saved.is_empty() {
            s += &format!("{}\n", c.saved);
        }
        if !c.report.is_empty() {
            s += &format!("{}\n", c.report);
        }
        if !c.note.is_empty() {
            s += &format!("{}\n", c.note);
        }
        s
    });
    if let Some(e) = doc().get_element_by_id("clean-out") {
        e.set_text_content(Some(&t));
    }
}

fn load_file(bytes: &[u8]) {
    match Net::from_bytes(bytes) {
        Ok(n) => {
            let steps = n.steps;
            with(|c| {
                c.net = n;
                c.gpu = None;
                c.loss = 0.0;
                c.report.clear();
            });
            set_note(&format!(
                "Model loaded (trained for {steps} steps). The optimizer's memory starts fresh. Choose the save file (the same one to keep going, or a new one), then Start training."
            ));
        }
        Err(e) => set_note(&format!("The file was not loaded: {e}")),
    }
}

pub(crate) fn init() {
    let click = |id: &str, f: Box<dyn FnMut()>| {
        let c = Closure::<dyn FnMut()>::new(f);
        el::<web_sys::HtmlElement>(id).set_onclick(Some(c.as_ref().unchecked_ref()));
        c.forget();
    };
    click("clean-file-choose", Box::new(choose_file));
    click(
        "clean-run",
        Box::new(|| {
            if with(|c| c.running) {
                stop();
            } else {
                start();
            }
        }),
    );
    click(
        "clean-load",
        Box::new(|| el::<HtmlInputElement>("clean-load-file").click()),
    );
    click(
        "clean-save-now",
        Box::new(|| {
            wasm_bindgen_futures::spawn_local(async {
                if with(|c| c.file.is_none()) {
                    set_note("Choose the save file first.");
                    return;
                }
                match checkpoint("button").await {
                    Ok(()) => show_counts(),
                    Err(e) => set_note(&e),
                }
            });
        }),
    );
    click(
        "clean-clear",
        Box::new(|| {
            with(|c| {
                c.samples.clear();
                c.bytes = 0;
            });
            show_counts();
        }),
    );
    let input = el::<HtmlInputElement>("clean-load-file");
    let cb = Closure::<dyn FnMut()>::new(move || {
        let input = el::<HtmlInputElement>("clean-load-file");
        let Some(f) = input.files().and_then(|f| f.get(0)) else {
            return;
        };
        input.set_value("");
        wasm_bindgen_futures::spawn_local(async move {
            match JsFuture::from(f.array_buffer()).await {
                Ok(b) => load_file(&Uint8Array::new(&b).to_vec()),
                Err(e) => set_note(&format!("The file could not be read: {}", err_text(&e))),
            }
        });
    });
    input.set_onchange(Some(cb.as_ref().unchecked_ref()));
    cb.forget();
    set_button();
    show_counts();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_file_round_trips_and_refuses_wrong_files() {
        let mut n = Net::fresh();
        n.steps = 1234;
        let b = n.to_bytes();
        let m = Net::from_bytes(&b).expect("loads");
        assert_eq!(m.steps, 1234);
        assert_eq!(m.params, n.params);
        assert!(Net::from_bytes(&b[..b.len() - 4]).is_err());
        assert!(Net::from_bytes(b"nonsense nonsense nonsense").is_err());
        assert_eq!(param_count(&n.layers), n.params.len());
    }

    #[test]
    fn held_out_pairs_are_not_trained_on_and_neighbours_are_skipped() {
        for seq in 0..400u64 {
            if is_test(seq) {
                assert!(near_test(seq));
            }
            if !near_test(seq) {
                assert!(!is_test(seq));
                for d in 1..=GAP {
                    assert!(!is_test(seq + d) && !is_test(seq.saturating_sub(d)) || seq < d);
                }
            }
        }
        let held = (0..1000u64).filter(|s| is_test(*s)).count();
        assert_eq!(held, 200);
    }

    /// The net learns a simple correction: the truth is the render with a fixed colour shift and holes filled with a constant.
    #[test]
    fn the_net_learns_a_simple_correction() {
        let mut c = Clean::new_for_test();
        for k in 0..110u64 {
            let (w, h) = (64usize, 64usize);
            let mut render = vec![0u8; w * h * 4];
            let mut truth = vec![0u8; w * h * 3];
            let depth = vec![100u8; w * h];
            for i in 0..w * h {
                let (x, y) = (i % w, i / w);
                let hole = (x / 8 + y / 8 + k as usize).is_multiple_of(5);
                let v = ((x * 3 + y * 2) % 200) as u8;
                if !hole {
                    render[i * 4..i * 4 + 4].copy_from_slice(&[v, v / 2, 40, 255]);
                }
                truth[i * 3..i * 3 + 3].copy_from_slice(&[v.saturating_add(30), v / 2, 70]);
            }
            let seq = c.seq;
            c.seq += 1;
            c.samples.push_back(Sample {
                seq,
                far: false,
                w,
                h,
                render,
                depth,
                truth,
            });
        }
        let before = score(&c, &c.net.params, false).expect("held-out pairs exist");
        for _ in 0..120 {
            let (x, t, m) = next_batch(&mut c).expect("enough pairs");
            let n = &mut c.net;
            fast::train_step(
                &n.layers,
                &mut n.params,
                &mut n.adam,
                (&x, &t, &m),
                Loss::L1,
                3e-3,
                BATCH,
                P,
            );
        }
        let after = score(&c, &c.net.params, false).expect("score");
        assert!(
            after.cleaned < 0.6 * before.raw,
            "cleaned {} against raw {}",
            after.cleaned,
            before.raw
        );
    }

    impl Clean {
        fn new_for_test() -> Self {
            Self {
                samples: VecDeque::new(),
                bytes: 0,
                seq: 0,
                net: Net::fresh(),
                gpu: None,
                rng: 0x9e37_79b9_7f4a_7c15,
                loss: 0.0,
                ms_step: 0.0,
                report: String::new(),
                saved: String::new(),
                file: None,
                file_name: String::new(),
                running: false,
                alive: false,
                note: String::new(),
            }
        }
    }
}
