//! The tiny ground trainer (Biff's plan, 11 Dec 2026): a small convolutional net that learns, from the far view of road and sidewalk cells,
//! what the later close-up of the same cells looks like. It trains in the page on the CPU (`birdseye_core::convnet::fast`, matrix products) or,
//! when Compute is WebGPU, on the graphics card with the hand-written kernels of `gpu_train.rs` (the same maths, checked against each other),
//! on data the memory collects while a clip or the camera runs (`birdseye_core::learn`). The net is plain Rust (a flat weight vector), painting,
//! scoring, saving and exporting read it on the CPU whichever side trained it; it is saved as the small file format of `GroundNet::to_bytes`. The metric and its limits are written in CLAUDE.md before the first run.
use crate::gpu_train::GpuNet;
use crate::{doc, el, now, out, set_class, settings, sleep, status, storage};
use birdseye_core::convnet::{fast, param_count, Adam, Layer, Lcg, Loss};
use birdseye_core::grid::Grid;
use birdseye_core::learn::{coverage, region, Baselines, Dataset, BY_RUN_MIN, CH_IN, P};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::HtmlInputElement;

/// Channels of the hidden layers for Tiny, Small, Medium.
const WIDTH: [usize; 3] = [8, 16, 96];
/// Extra hidden layers between the second and the last convolution (Tiny and Small have none: three layers in all, as before, so their saved
/// files and scores stay valid). Medium has six layers of 96 channels, about 340,000 parameters: a net that keeps a many-core CPU busy.
const EXTRA: [usize; 3] = [0, 0, 3];
const NAMES: [&str; 3] = ["Tiny", "Small", "Medium"];
const BATCH: usize = 8;
const LR: f64 = 3e-3;
/// Steps of the training phase after a clip has ended, and its longest duration.
const FINAL_STEPS: usize = 600;
const FINAL_MS: f64 = 60_000.0;
/// A held-out test set smaller than this is "inconclusive" (CLAUDE.md, limit L1).
const MIN_TEST_PATCHES: usize = 20;
/// Cells (a side) of the region the net paints for the Render view.
const PAINT: i32 = 128;
/// Diffusion: noise levels t (cosine schedule, alpha_bar = cos^2(t pi / 2)), the sampling steps for scoring and for painting, samples averaged for the score.
const T_MIN: f32 = 0.02;
const T_MAX: f32 = 0.98;
/// Noise level a previously painted cell is brought back to before it is denoised again (0.98 = pure noise, 0.02 = no noise).
const T_PREV: f32 = 0.45;
/// Diffusion works on the RESIDUAL (near colour minus far colour) in units of `RES`, so that a net that has learned nothing gives the far
/// colour back and the global colour shift between the far and the near view is a small, centred target instead of the whole colour.
const RES: f32 = 0.5;
const STEPS_SCORE: usize = 8;
const NET_SEED: u64 = 0x5eed_0017;
const STEPS_PAINT: usize = 6;
const SAMPLES_SCORE: usize = 4;
/// Extra input channels of the noise predictor: the noisy colour (3) and the noise level (1).
const DIFF_EXTRA: usize = 4;
const ARCH_NAMES: [&str; 2] = ["Regression", "Diffusion"];

/// The ground net: a stack of 3x3 convolutions (ReLU after all but the last) and its weights as one flat vector (the order of
/// `convnet::offsets`, the same the graphics card trains).
#[derive(Clone)]
pub struct GroundNet {
    layers: Vec<Layer>,
    params: Vec<f32>,
}

/// First bytes of a saved ground net: the format name and version.
const MAGIC: &[u8; 8] = b"FSDGND1\n";

impl GroundNet {
    fn new(size: usize, in_ch: usize) -> Self {
        let w = WIDTH[size];
        let mut chans = vec![in_ch, w, w];
        chans.extend(std::iter::repeat_n(w, EXTRA[size]));
        chans.push(3);
        let layers: Vec<Layer> = chans
            .windows(2)
            .enumerate()
            .map(|(i, c)| Layer {
                cin: c[0],
                cout: c[1],
                relu: i + 2 < chans.len(),
            })
            .collect();
        // the same start every time (a run can be repeated); the control run and the real run also start from the same weights.
        // Uniform within +-1/sqrt(fan-in), weights and biases (the usual start of a convolution)
        let mut rng = Lcg(NET_SEED);
        let mut params = Vec::with_capacity(param_count(&layers));
        for l in &layers {
            let bound = 1.0 / ((l.cin * 9) as f32).sqrt();
            params.extend((0..l.weights() + l.cout).map(|_| rng.uniform() * bound));
        }
        Self { layers, params }
    }
    fn num_params(&self) -> usize {
        self.params.len()
    }
    /// `x`: batch x CH_IN x p x p. The answer is the far colour plus a learned correction, so a net that has learned nothing useful is
    /// off by its random correction (the render shows noise) and not by the whole colour.
    fn forward(&self, x: &[f32], b: usize, p: usize) -> Vec<f32> {
        let mut out = self.raw(x, b, p);
        for bi in 0..b {
            for k in 0..3 * p * p {
                out[bi * 3 * p * p + k] += x[bi * CH_IN * p * p + k];
            }
        }
        out
    }
    fn raw(&self, x: &[f32], b: usize, p: usize) -> Vec<f32> {
        fast::infer(&self.layers, &self.params, x, b, p)
    }
    /// The diffusion net: the clean residual (see `Learn::colours`) in `xt` (batch x 3 x p x p, colours in -1..1 plus noise), given the far view
    /// `cond` (CH_IN channels) and the noise level `t` (batch x 1 x p x p).
    fn eps(&self, xt: &[f32], cond: &[f32], t: &[f32], b: usize, p: usize) -> Vec<f32> {
        let pp = p * p;
        let mut input = Vec::with_capacity(b * (4 + CH_IN) * pp);
        for bi in 0..b {
            input.extend_from_slice(&xt[bi * 3 * pp..(bi + 1) * 3 * pp]);
            input.extend_from_slice(&cond[bi * CH_IN * pp..(bi + 1) * CH_IN * pp]);
            input.extend_from_slice(&t[bi * pp..(bi + 1) * pp]);
        }
        self.raw(&input, b, p)
    }

    /// The file: the format name, the layer count and every layer's channels, then the weights (all little endian).
    fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend((self.layers.len() as u32).to_le_bytes());
        for l in &self.layers {
            out.extend((l.cin as u32).to_le_bytes());
            out.extend((l.cout as u32).to_le_bytes());
        }
        out.extend(self.params.iter().flat_map(|v| v.to_le_bytes()));
        out
    }

    /// Replaces the weights with those of a saved net of exactly this shape; says what is wrong otherwise and changes nothing.
    fn load_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let u32_at = |at: usize| -> Option<usize> {
            bytes
                .get(at..at + 4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
        };
        if !bytes.starts_with(MAGIC) {
            return Err("this is not a ground model of this app's format (models saved by builds before the burn library was removed have to be trained again)".into());
        }
        let n = u32_at(MAGIC.len()).ok_or("the file ends inside its header")?;
        if n != self.layers.len() {
            return Err(format!(
                "the file has {n} layers, this net {}",
                self.layers.len()
            ));
        }
        for (i, l) in self.layers.iter().enumerate() {
            let at = MAGIC.len() + 4 + 8 * i;
            let (cin, cout) = (
                u32_at(at).ok_or("the file ends inside its header")?,
                u32_at(at + 4).ok_or("the file ends inside its header")?,
            );
            if (cin, cout) != (l.cin, l.cout) {
                return Err(format!(
                    "layer {} of the file is {cin} -> {cout} channels, this net {} -> {}",
                    i + 1,
                    l.cin,
                    l.cout
                ));
            }
        }
        let data = &bytes[MAGIC.len() + 4 + 8 * n..];
        if data.len() != 4 * self.params.len() {
            return Err(format!(
                "the file holds {} weights, this net {}",
                data.len() / 4,
                self.params.len()
            ));
        }
        let new: Vec<f32> = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        if new.iter().any(|v| !v.is_finite()) {
            return Err("the file holds weights that are not numbers".into());
        }
        self.params = new;
        Ok(())
    }
}

/// The held-out result of one net: the colour error (the mean of several samples for a diffusion net), the error of a single sample,
/// and the local contrast (mean colour step between neighbouring cells, 0..255) of its output and of the targets: how much detail it has.
#[derive(Clone, Copy, Default)]
struct Held {
    mae: f64,
    single: f64,
    contrast: f64,
    contrast_target: f64,
}

/// One batch in the form both trainers take (see `Learn::next_batch`).
struct Batch {
    input: Vec<f32>,
    target: Vec<f32>,
    mask: Vec<f32>,
    loss: Loss,
}

struct Learn {
    size: usize,
    arch: usize,
    rng: u64,
    net: Option<GroundNet>,
    opt: Option<Adam>,
    /// the net on the graphics card with its optimizer (Compute = WebGPU); `net` stays the CPU copy that painting, scoring and saving read,
    /// brought up to date after every burst of GPU steps. Dropped whenever the CPU net is replaced (load, reset, import, control run).
    gpu: Option<Rc<GpuNet>>,
    /// the weights the net started from, to score "random weights" against the same test patches
    init_bytes: Vec<u8>,
    data: Dataset,
    steps: usize,
    loss: f32,
    step_ms: f64,
    pictures: usize,
    held: Option<Held>,
    base: Baselines,
    cover: (usize, usize, usize, usize),
    paint: HashMap<(i32, i32), [u8; 3]>,
    paint_at: f64,
    paint_ms: f64,
    /// the baseline's gain and offset (colours 0..1) fitted on the collected patches, and the picture count it was fitted at
    affine: Option<(usize, [f64; 3], [f64; 3])>,
    /// mean colour change (0..255) of the painted cells between the last two paintings, and how many cells it was measured on
    flicker: (f64, usize),
    saved_steps: usize,
}

thread_local! {
    static L: RefCell<Option<Learn>> = const { RefCell::new(None) };
    /// a picture has reached the memory since this run started (the networks are loaded and have answered)
    static FED: Cell<bool> = const { Cell::new(false) };
    /// Training paused with the label under the camera switch (the picture feed and the collecting of patches go on)
    static PAUSED: Cell<bool> = const { Cell::new(false) };
}

/// Whether the net takes training steps now: development mode and "Enable training" on, not paused, and for a camera also "Train on the
/// live camera". Patches are collected whenever training is enabled, paused or not.
pub(crate) fn training_now(from_file: bool) -> bool {
    enabled() && !baseline_selected() && !PAUSED.with(|p| p.get()) && (from_file || on_camera())
}

/// "Learned by: Baseline": the Render view paints ground with the per-channel gain and offset fitted on the collected patches, a rule with
/// two numbers per colour and no network. It is what a net has to beat (see the held-out score), so it is drawn the same way and can be
/// compared by eye. Nothing is trained while it is chosen (patches are still collected).
pub(crate) fn baseline_selected() -> bool {
    settings::is("trainarch", "baseline")
}

/// The baseline's gain and offset per channel (colours 0..1), fitted on the collected patches; identity while there are none. Refitted
/// once per picture at most.
pub(crate) fn baseline_fit() -> ([f64; 3], [f64; 3]) {
    L.with(|l| {
        let mut l = l.borrow_mut();
        let Some(x) = l.as_mut() else {
            return ([1.0; 3], [0.0; 3]);
        };
        if let Some((at, g, o)) = x.affine {
            if at == x.pictures {
                return (g, o);
            }
        }
        let (g, o) = x.data.affine_fit();
        x.affine = Some((x.pictures, g, o));
        (g, o)
    })
}

/// A far colour (0..255) as the baseline expects it to look from close by.
pub(crate) fn baseline_apply(fit: &([f64; 3], [f64; 3]), far: [f32; 3]) -> [u8; 3] {
    let mut out = [0u8; 3];
    for c in 0..3 {
        let v = fit.0[c] * f64::from(far[c]) / 255.0 + fit.1[c];
        out[c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    out
}

/// The small label under the camera / video switch: hidden unless "Enable training" is on (in development mode), else "Training on" or
/// "Training off"; a tap turns training on or off without touching the picture feed.
pub(crate) fn update_label() {
    let shown = enabled();
    set_class("pc-train", "d-none", !shown);
    if !shown {
        return;
    }
    let on = training_now(crate::source_is_file());
    // "on" only means something once a picture has been through the networks into the memory; before that nothing can train
    let fed = FED.with(|f| f.get());
    set_class("pc-train", "on", on && fed);
    el::<web_sys::HtmlElement>("pc-train-t").set_text_content(Some(if !on {
        "Training off"
    } else if fed {
        "Training on"
    } else {
        "Training waits for the networks"
    }));
}

fn toggle_training() {
    let from_file = crate::source_is_file();
    if training_now(from_file) {
        PAUSED.with(|p| p.set(true));
    } else {
        PAUSED.with(|p| p.set(false));
        // a camera trains only with "Train on the live camera": the tap turns that on too
        if !from_file && !on_camera() {
            let c = el::<HtmlInputElement>("sw-train-cam");
            c.set_checked(true);
            let _ = c.dispatch_event(&web_sys::Event::new("change").unwrap());
        }
    }
    update_label();
}

/// "Score only" (a setting): collect patches and score the loaded model on them, never train and never overwrite the saved model.
fn frozen() -> bool {
    settings::on("freeze")
}

fn key(size: usize, arch: usize) -> String {
    if arch == 0 {
        format!("fsd-ground-{}", NAMES[size].to_lowercase())
    } else {
        format!("fsd-ground-diff-{}", NAMES[size].to_lowercase())
    }
}

fn in_channels(arch: usize) -> usize {
    if arch == 0 {
        CH_IN
    } else {
        CH_IN + DIFF_EXTRA
    }
}

/// Gaussian noise from a xorshift state (Box-Muller).
fn gauss(s: &mut u64) -> f32 {
    let mut next = || {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let (u1, u2) = (next(), next());
    ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
}

fn alpha_bar(t: f32) -> f32 {
    (t * std::f32::consts::FRAC_PI_2).cos().powi(2)
}

/// Training is switched on (development mode and "Enable training").
pub(crate) fn enabled() -> bool {
    settings::on("dev") && settings::on("train")
}
fn on_camera() -> bool {
    settings::on("train-cam")
}

const SIZE_KEYS: [&str; 3] = ["tiny", "small", "medium"];
pub(crate) fn size() -> usize {
    SIZE_KEYS
        .iter()
        .position(|k| settings::is("trainsize", k))
        .unwrap_or(0)
}
fn arch() -> usize {
    usize::from(settings::is("trainarch", "diffusion"))
}

/// The segments of the Render view; each has its own colour setting `colour-<segment>` (and, later, its own small model; only the ground
/// has one now).
pub(crate) const SEGMENTS: [&str; 6] = ["ground", "houses", "signs", "green", "vehicles", "people"];

/// How a segment is coloured in the Render view.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Colours {
    Classes,
    Camera,
    Learned,
    /// not drawn at all (the memory still collects it)
    Hidden,
}

/// The colour mode of every segment, read once per drawing.
pub(crate) fn colour_modes() -> [Colours; 6] {
    SEGMENTS.map(
        |seg| match settings::get(&format!("colour-{seg}")).as_str() {
            "camera" => Colours::Camera,
            "learned" => Colours::Learned,
            "hidden" => Colours::Hidden,
            _ => Colours::Classes,
        },
    )
}

/// The segment a Cityscapes class belongs to.
pub(crate) fn segment_of(class: u8) -> usize {
    match class {
        0 | 1 | 9 => 0,
        5..=7 => 2,
        8 => 3,
        13..=16 => 4,
        11 | 12 | 17 | 18 => 5,
        _ => 1,
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// bytes <-> text for the browser's storage (base64 by hand: 4 lines, no crate)

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16
            | (*c.get(1).unwrap_or(&0) as u32) << 8
            | *c.get(2).unwrap_or(&0) as u32;
        for k in 0..4 {
            if k <= c.len() {
                s.push(B64[(n >> (18 - 6 * k) & 63) as usize] as char);
            } else {
                s.push('=');
            }
        }
    }
    s
}

fn unb64(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0);
    for ch in s.bytes().filter(|&c| c != b'=') {
        let v = B64.iter().position(|&b| b == ch)? as u32;
        acc = acc << 6 | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits & 0xff) as u8);
        }
    }
    Some(out)
}

// ---------------------------------------------------------------------------------------------------------------------------------

fn weights_of(net: &GroundNet) -> Vec<u8> {
    net.to_bytes()
}

fn load_weights(net: &mut GroundNet, bytes: &[u8]) -> Result<(), String> {
    net.load_bytes(bytes)
}

impl Learn {
    fn new(size: usize, arch: usize) -> Self {
        let mut net = GroundNet::new(size, in_channels(arch));
        let init_bytes = weights_of(&net);
        let mut steps = 0;
        // a saved model of this size is loaded like the depth and segmentation weights
        if let Some(bytes) = storage()
            .and_then(|s| s.get_item(&key(size, arch)).ok().flatten())
            .and_then(|t| unb64(&t))
        {
            match load_weights(&mut net, &bytes) {
                Ok(()) => {
                    steps = storage()
                        .and_then(|s| {
                            s.get_item(&format!("{}-steps", key(size, arch)))
                                .ok()
                                .flatten()
                        })
                        .and_then(|t| t.parse().ok())
                        .unwrap_or(0);
                }
                // said, not hidden: the net starts from random weights and the saved copy stays in the browser
                Err(e) => crate::status(
                    &format!("The saved model of this size was not loaded (training starts from random weights): {e}"),
                    true,
                ),
            }
        }
        Self {
            size,
            arch,
            rng: 0x2545_f491_4f6c_dd1d,
            net: Some(net),
            opt: None,
            gpu: None,
            init_bytes,
            data: Dataset::new(600, 5),
            steps,
            loss: 0.0,
            step_ms: 0.0,
            pictures: 0,
            held: None,
            base: Baselines::default(),
            cover: (0, 0, 0, 0),
            paint: HashMap::new(),
            paint_at: 0.0,
            paint_ms: 0.0,
            affine: None,
            flicker: (0.0, 0),
            saved_steps: steps,
        }
    }

    fn new_net(&self) -> GroundNet {
        GroundNet::new(self.size, in_channels(self.arch))
    }

    fn params(&self) -> usize {
        self.net.as_ref().map_or(0, GroundNet::num_params)
    }

    fn normal(&mut self, n: usize) -> Vec<f32> {
        let mut st = self.rng;
        let v = (0..n).map(|_| gauss(&mut st)).collect();
        self.rng = st;
        v
    }

    /// A random batch of training patches in the form both trainers take: the net's raw output (`GroundNet::raw`) is compared with `target`
    /// under the mask; `shuffled`: the control run (targets of other patches).
    /// Regression: L1 between the raw output and (near colour minus far colour), which is the colour error of "far colour plus a
    /// correction". Diffusion: L2 between the raw output and the clean residual, given the noisy residual, the far view and the noise level.
    fn next_batch(&mut self, shuffled: bool) -> Option<Batch> {
        let (xi, xt, mask) = self.data.batch(BATCH, shuffled)?;
        let pp = P * P;
        if self.arch == 0 {
            let mut target = xt;
            for bi in 0..BATCH {
                for k in 0..3 * pp {
                    target[bi * 3 * pp + k] -= xi[bi * CH_IN * pp + k];
                }
            }
            return Some(Batch {
                input: xi,
                target,
                mask,
                loss: Loss::L1,
            });
        }
        // x0: the near colour as -1..1 (relative to the far colour); xt = sqrt(ab) x0 + sqrt(1 - ab) noise, one noise level per patch
        let noise = self.normal(BATCH * 3 * pp);
        let ts: Vec<f32> = (0..BATCH)
            .map(|_| {
                let u = (self.normal(1)[0] * 0.5 + 0.5).clamp(0.0, 1.0);
                T_MIN + (T_MAX - T_MIN) * u
            })
            .collect();
        let ch = CH_IN + DIFF_EXTRA;
        let mut input = Vec::with_capacity(BATCH * ch * pp);
        let mut target = Vec::with_capacity(BATCH * 3 * pp);
        for (bi, &t) in ts.iter().enumerate() {
            let ab = alpha_bar(t);
            let (sa, sb) = (ab.sqrt(), (1.0 - ab).sqrt());
            let x0: Vec<f32> = (0..3 * pp)
                .map(|k| ((xt[bi * 3 * pp + k] - xi[bi * CH_IN * pp + k]) / RES).clamp(-1.0, 1.0))
                .collect();
            // the net's input: the noisy residual, the far view, the noise level
            input.extend((0..3 * pp).map(|k| x0[k] * sa + noise[bi * 3 * pp + k] * sb));
            input.extend_from_slice(&xi[bi * CH_IN * pp..(bi + 1) * CH_IN * pp]);
            input.extend(std::iter::repeat_n(t, pp));
            target.extend(x0);
        }
        Some(Batch {
            input,
            target,
            mask,
            loss: Loss::L2,
        })
    }

    /// One Adam step on the CPU on a random batch: the loss before the step.
    fn step_raw(&mut self, shuffled: bool) -> Option<f32> {
        let bt = self.next_batch(shuffled)?;
        let net = self.net.as_mut()?;
        let adam = self.opt.get_or_insert_with(|| Adam::new(net.params.len()));
        let loss = fast::train_step(
            &net.layers,
            &mut net.params,
            adam,
            (&bt.input, &bt.target, &bt.mask),
            bt.loss,
            LR as f32,
            BATCH,
            P,
        );
        self.steps += 1;
        Some(loss)
    }

    fn time_step(&mut self, ms: f64) {
        self.step_ms = if self.step_ms == 0.0 {
            ms
        } else {
            self.step_ms * 0.9 + ms * 0.1
        };
    }

    /// One step on the CPU: the loss is read at once.
    fn step(&mut self, shuffled: bool) -> Option<f32> {
        let t0 = now();
        let l = self.step_raw(shuffled)?;
        self.loss = l;
        self.time_step(now() - t0);
        Some(l)
    }

    /// Colours (0..1, batch x 3 x h x w, flat) a net gives for far views `cond` (batch x CH_IN x h x w): regression is one pass; diffusion
    /// starts from `noise` (batch x 3 x h x w, standard normal) and denoises in `steps` DDIM steps (no extra randomness).
    /// `prev`: the colours painted the last time (0..1, batch x 3 x h x w) and where they exist (batch x h x w): such cells do not start from
    /// pure noise but from the previous picture with noise added up to the level `T_PREV` ("previous frame, add noise, denoise"), so
    /// the ground keeps its look from picture to picture and needs a shorter way down. Each cell has its own noise level (the net gets the
    /// level of every cell as a plane).
    #[allow(clippy::too_many_arguments)]
    fn colours(
        &self,
        net: &GroundNet,
        cond: Vec<f32>,
        noise: Vec<f32>,
        (b, h, w): (usize, usize, usize),
        steps: usize,
        prev: Option<(&[f32], &[bool])>,
    ) -> Vec<f32> {
        if self.arch == 0 {
            return net
                .forward(&cond, b, h)
                .into_iter()
                .map(|v| v.clamp(0.0, 1.0))
                .collect();
        }
        let hw = h * w;
        let n = b * hw;
        // the noise level every cell starts from
        let start: Vec<f32> = (0..n)
            .map(|i| match prev {
                Some((_, has)) if has[i] => T_PREV,
                _ => T_MAX,
            })
            .collect();
        let mut x = noise;
        if let Some((p, has)) = prev {
            for bi in 0..b {
                for i in 0..hw {
                    if has[bi * hw + i] {
                        let ab = alpha_bar(T_PREV);
                        for c in 0..3 {
                            let k = (bi * 3 + c) * hw + i;
                            let far = cond[bi * CH_IN * hw + c * hw + i];
                            let r = ((p[k] - far) / RES).clamp(-1.0, 1.0);
                            x[k] = ab.sqrt() * r + (1.0 - ab).sqrt() * x[k];
                        }
                    }
                }
            }
        }
        // the noise level of every cell after a fraction `f` of the way down
        let level =
            |f: f32| -> Vec<f32> { start.iter().map(|&t0| t0 - (t0 - T_MIN) * f).collect() };
        for k in 0..steps {
            let t = level(k as f32 / steps as f32);
            let mut x0 = net.eps(&x, &cond, &t, b, h);
            for v in &mut x0 {
                *v = v.clamp(-1.0, 1.0);
            }
            if k + 1 == steps {
                x = x0;
                break;
            }
            let tn = level((k + 1) as f32 / steps as f32);
            for bi in 0..b {
                for i in 0..hw {
                    let (sa, sb) = (
                        alpha_bar(t[bi * hw + i]).sqrt(),
                        (1.0 - alpha_bar(t[bi * hw + i])).sqrt(),
                    );
                    let (san, sbn) = (
                        alpha_bar(tn[bi * hw + i]).sqrt(),
                        (1.0 - alpha_bar(tn[bi * hw + i])).sqrt(),
                    );
                    for c in 0..3 {
                        let at = (bi * 3 + c) * hw + i;
                        let eps = (x[at] - x0[at] * sa) / sb;
                        x[at] = x0[at] * san + eps * sbn;
                    }
                }
            }
        }
        (0..b * 3 * hw)
            .map(|at| {
                let (bi, c, i) = (at / (3 * hw), at / hw % 3, at % hw);
                (x[at] * RES + cond[bi * CH_IN * hw + c * hw + i]).clamp(0.0, 1.0)
            })
            .collect()
    }

    /// The held-out result of a net: `k` samples per patch (diffusion; regression is deterministic), `steps` denoising steps.
    fn score(&self, net: &GroundNet, k: usize, steps: usize) -> Held {
        let tests = self.data.test_patches();
        let n = P * P;
        let k = if self.arch == 0 { 1 } else { k.max(1) };
        let (mut e_mean, mut e_one, mut c_pred, mut c_tgt) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut cells, mut pairs) = (0usize, 0usize);
        let mut st = 0x9e37_79b9_u64;
        for chunk in tests.chunks(16) {
            let b = chunk.len();
            let mut xi = Vec::with_capacity(b * CH_IN * n);
            for p in chunk {
                xi.extend_from_slice(&p.input);
            }
            // k samples of every patch of the chunk, each from its own noise
            let samples: Vec<Vec<f32>> = (0..k)
                .map(|_| {
                    let noise: Vec<f32> = (0..b * 3 * n).map(|_| gauss(&mut st)).collect();
                    self.colours(net, xi.clone(), noise, (b, P, P), steps, None)
                })
                .collect();
            for (pi, p) in chunk.iter().enumerate() {
                let at = |s: usize, c: usize, i: usize| samples[s][(pi * 3 + c) * n + i];
                for i in 0..n {
                    if p.mask[i] > 0.0 {
                        for c in 0..3 {
                            let mean = (0..k).map(|s| at(s, c, i)).sum::<f32>() / k as f32;
                            e_mean += ((mean - p.target[c * n + i]).abs() * 255.0) as f64;
                            e_one += ((at(0, c, i) - p.target[c * n + i]).abs() * 255.0) as f64;
                        }
                        cells += 1;
                        // detail: the colour step to the right and downwards neighbour, where both cells are scored
                        for (di, ok) in [(1usize, i % P + 1 < P), (P, i / P + 1 < P)] {
                            if ok && p.mask[i + di] > 0.0 {
                                for c in 0..3 {
                                    c_pred +=
                                        ((at(0, c, i) - at(0, c, i + di)).abs() * 255.0) as f64;
                                    c_tgt +=
                                        ((p.target[c * n + i] - p.target[c * n + i + di]).abs()
                                            * 255.0) as f64;
                                }
                                pairs += 1;
                            }
                        }
                    }
                }
            }
        }
        let d = 3.0 * cells.max(1) as f64;
        let dp = 3.0 * pairs.max(1) as f64;
        Held {
            mae: e_mean / d,
            single: e_one / d,
            contrast: c_pred / dp,
            contrast_target: c_tgt / dp,
        }
    }

    /// `quick`: while training (few samples and steps); otherwise the full score of the report.
    fn evaluate(&mut self, quick: bool) {
        self.base = self.data.baselines();
        if let Some(net) = &self.net {
            let (k, steps) = if quick {
                (1, 4)
            } else {
                (SAMPLES_SCORE, STEPS_SCORE)
            };
            self.held = Some(self.score(net, k, steps));
        }
    }

    /// Paints the ground around the rider with the net: the colour it expects the ground to have close up. A diffusion net is sampled with
    /// the noise of every cell fixed by its place, so the picture does not flicker when the rider moves.
    fn repaint(&mut self, grid: &Grid, pos: [f64; 3]) {
        let t0 = now();
        let (ci, cj) = grid.lattice_of(pos[0] as f32, pos[2] as f32);
        let (i0, j0) = (ci - PAINT / 2, cj - PAINT / 2);
        let w = PAINT as usize;
        let (input, _, _) = region(grid, (i0, j0), (w, w), false);
        let n = w * w;
        let mut noise = Vec::new();
        if self.arch == 1 {
            noise = vec![0.0f32; 3 * n];
            for y in 0..w {
                for x in 0..w {
                    let mut st = ((i0 + x as i32) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        ^ ((j0 + y as i32) as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
                        | 1;
                    for c in 0..3 {
                        noise[c * n + y * w + x] = gauss(&mut st);
                    }
                }
            }
        }
        let Some(net) = &self.net else { return };
        // the ground painted last time, noised and denoised again (cells never painted start from noise)
        let (mut prev, mut has) = (vec![0.0f32; 3 * n], vec![false; n]);
        if self.arch == 1 && settings::on("reuse") {
            for y in 0..w {
                for x in 0..w {
                    if let Some(c) = self.paint.get(&(i0 + x as i32, j0 + y as i32)) {
                        has[y * w + x] = true;
                        for ch in 0..3 {
                            prev[ch * n + y * w + x] = c[ch] as f32 / 255.0;
                        }
                    }
                }
            }
        }
        let out = self.colours(
            net,
            input.clone(),
            noise,
            (1, w, w),
            STEPS_PAINT,
            has.iter().any(|&h| h).then_some((&prev[..], &has[..])),
        );
        let old = std::mem::take(&mut self.paint);
        let (mut change, mut both) = (0.0f64, 0usize);
        for y in 0..w {
            for x in 0..w {
                let k = y * w + x;
                // only where a far view exists: that is what the net was given
                if input[3 * n + k] > 0.0 {
                    let c = |ch: usize| (out[ch * n + k] * 255.0) as u8;
                    let tag = (i0 + x as i32, j0 + y as i32);
                    let col = [c(0), c(1), c(2)];
                    if let Some(o) = old.get(&tag) {
                        change += (0..3)
                            .map(|i| (o[i] as f64 - col[i] as f64).abs())
                            .sum::<f64>()
                            / 3.0;
                        both += 1;
                    }
                    self.paint.insert(tag, col);
                }
            }
        }
        if both > 0 {
            self.flicker = (change / both as f64, both);
        }
        self.paint_at = now();
        self.paint_ms = self.paint_at - t0;
    }

    fn save(&mut self) -> Result<usize, String> {
        let net = self.net.as_ref().ok_or("no model")?;
        let text = b64(&weights_of(net));
        let st = storage().ok_or("the browser has no storage")?;
        st.set_item(&key(self.size, self.arch), &text)
            .map_err(|e| {
                format!(
                    "the browser refused to store the model: {} (the browser's storage is full: other saved models or settings use it)",
                    crate::err_text(&e)
                )
            })?;
        st.set_item(
            &format!("{}-steps", key(self.size, self.arch)),
            &self.steps.to_string(),
        )
        .map_err(|e| {
            format!(
                "the browser refused to store the step count: {}",
                crate::err_text(&e)
            )
        })?;
        self.saved_steps = self.steps;
        Ok(text.len())
    }

    fn model_line(&self) -> String {
        if baseline_selected() {
            let (g, o) = self.data.affine_fit();
            return format!(
                "Baseline (no network, nothing to train): far colour x gain + offset per channel, fitted on {} patches · gain {:.2} {:.2} {:.2} · offset {:+.2} {:+.2} {:+.2}",
                self.data.len(),
                g[0], g[1], g[2], o[0], o[1], o[2]
            );
        }
        format!(
            "Model: {} {} · {} parameters · trains on the {} · {} training steps{}",
            ARCH_NAMES[self.arch],
            NAMES[self.size],
            self.params(),
            if use_gpu() { "GPU" } else { "CPU" },
            self.steps,
            if self.steps == self.saved_steps && self.steps > 0 {
                " (as saved)"
            } else {
                ""
            }
        )
    }
}

fn with<R>(f: impl FnOnce(&mut Learn) -> R) -> R {
    L.with(|l| {
        let mut l = l.borrow_mut();
        let (s, a) = (size(), arch());
        if l.as_ref().is_none_or(|x| x.size != s || x.arch != a) {
            // another size or architecture starts from its own weights, on the same collected patches
            let old = l.take();
            let mut new = Learn::new(s, a);
            if let Some(o) = old {
                new.data = o.data;
                new.pictures = o.pictures;
                new.cover = o.cover;
                new.paint_at = 0.0;
            }
            *l = Some(new);
        }
        f(l.as_mut().unwrap())
    })
}

fn show_model() {
    let t = with(|l| l.model_line());
    el::<web_sys::HtmlElement>("train-model").set_text_content(Some(&t));
}

fn report_line(l: &Learn) -> String {
    let mut s = format!(
        "{} · loss {:.4} · {:.0} ms/step · {} patches from {} clips (train {}, test {}: {})\nlast picture, ground cells within 14 m: {} seen, {} with a far view, {} with a near view, {} with both",
        l.model_line(),
        l.loss,
        l.step_ms,
        l.data.len(),
        l.data.runs(),
        l.data.n_train(),
        l.base.patches,
        if l.data.runs() >= BY_RUN_MIN {
            "the newest clip, never trained on"
        } else {
            "held-out places of the clip"
        },
        l.cover.0,
        l.cover.1,
        l.cover.2,
        l.cover.3
    );
    if let Some(h) = l.held {
        s += &format!(
            "\npainting: change of the painted colour between pictures {:.1} on {} cells ({})\nheld-out colour error: copy the far colour {:.2} · constant {:.2} · gain+offset {:.2} · this net {:.2} (one sample {:.2})",
            l.flicker.0,
            l.flicker.1,
            if l.arch == 1 && settings::on("reuse") { "starts from the previous picture" } else { "starts from noise" },
            l.base.copy, l.base.constant, l.base.affine, h.mae, h.single
        );
    }
    s
}

// ---------------------------------------------------------------------------------------------------------------------------------
// the live loop's hooks

/// A new run starts: the old patches belong to another place.
pub(crate) fn on_run_start() {
    FED.with(|f| f.set(false));
    update_label();
    if !enabled() {
        return;
    }
    // the patches of the clips before stay: with three or more clips the newest one is the test set
    with(|l| {
        l.data.begin_run();
        l.pictures = 0;
        l.held = None;
    });
}

/// After a picture went into the memory: cut new patches out of it and train for about `budget_ms`.
pub(crate) fn tick(from_file: bool, budget_ms: f64) {
    // patches are collected whenever training is enabled for this source; steps only when it is not paused
    if !enabled() || !(from_file || on_camera()) {
        return;
    }
    let train = !PAUSED.with(|p| p.get()) && !baseline_selected();
    let mut gpu_wanted = false;
    let Some((_, steps)) = crate::render::with_grid(|grid, pos| {
        with(|l| {
            l.pictures += 1;
            l.data.harvest(grid, pos[0] as f32, pos[2] as f32, 14.0);
            l.cover = coverage(grid, pos[0] as f32, pos[2] as f32, 14.0);
            let t0 = now();
            let mut done = 0;
            // at least one step, then as many as fit in the budget (on the graphics card: a burst after this picture)
            gpu_wanted = train && !frozen() && l.data.n_train() > 0 && use_gpu();
            while train
                && !use_gpu()
                && !frozen()
                && l.data.n_train() > 0
                && (done == 0 || now() - t0 < budget_ms)
            {
                if l.step(false).is_none() {
                    break;
                }
                done += 1;
            }
            // a diffusion score samples several times: do it every few pictures while training
            if l.arch == 0 || l.pictures % 5 == 1 {
                l.evaluate(true);
            }
            if colour_modes()[0] == Colours::Learned
                && !baseline_selected()
                && now() - l.paint_at > (1500.0f64).max(4.0 * l.paint_ms)
            {
                l.repaint(grid, pos);
            }
            (true, done)
        })
    }) else {
        return;
    };
    if gpu_wanted && !GPU_BUSY.with(Cell::get) {
        wasm_bindgen_futures::spawn_local(async move {
            if let Err(e) = gpu_steps(usize::MAX, budget_ms, false, "").await {
                gpu_failed(&e);
            }
        });
    }
    if !FED.with(|f| f.replace(true)) {
        update_label();
    }
    let line = with(|l| report_line(l));
    el::<web_sys::HtmlElement>("train-out")
        .set_text_content(Some(&format!("{line}\n(+{steps} steps this picture)")));
    show_model();
}

/// The colour the Render view draws for a ground cell, or None to keep the class colour.
pub(crate) fn paint(tag: (i32, i32)) -> Option<[u8; 3]> {
    L.with(|l| l.borrow().as_ref().and_then(|x| x.paint.get(&tag).copied()))
}

/// A video clip ended: with training on (and not paused) the page trains a last phase on everything collected and writes the report.
pub(crate) fn clip_requested() -> bool {
    enabled() && !PAUSED.with(|p| p.get())
}

thread_local! {
    /// A burst of GPU steps is running (only one at a time: they share the net and the optimizer).
    static GPU_BUSY: Cell<bool> = const { Cell::new(false) };
}

/// Training runs on the graphics card when the card is one of the places (Compute: Auto with WebGPU in the browser, or WebGPU only).
fn use_gpu() -> bool {
    crate::webgpu()
}

/// The graphics card belongs to the trainer: Compute is WebGPU and training is running (a burst of steps is on the card, or training is on
/// and not paused). The networks (depth, segmentation) then run on the CPU and the background test waits, so every step has the whole card.
pub(crate) fn gpu_reserved() -> bool {
    use_gpu() && (GPU_BUSY.with(Cell::get) || training_now(crate::source_is_file()))
}

/// Makes sure the graphics card holds the net: made from the CPU net the first time and after the CPU net was replaced.
async fn gpu_ready() -> Result<Rc<GpuNet>, String> {
    if let Some(g) = with(|l| l.gpu.clone()) {
        return Ok(g);
    }
    let (layers, flat) = with(|l| l.net.as_ref().map(|n| (n.layers.clone(), n.params.clone())))
        .ok_or("there is no net to train")?;
    let g = Rc::new(GpuNet::new(&layers, BATCH, P, &flat).await?);
    with(|l| l.gpu = Some(g.clone()));
    Ok(g)
}

/// Reads the trained weights back from the graphics card into the CPU net (painting, scoring, saving and exporting read that one).
/// Nothing is written when the CPU net was replaced while the card was working (the card's copy is then stale).
async fn gpu_pull(g: &Rc<GpuNet>) -> Result<(), String> {
    let flat = g.weights().await?;
    with(|l| {
        if !l.gpu.as_ref().is_some_and(|x| Rc::ptr_eq(x, g)) {
            return Ok(());
        }
        let Some(cpu) = l.net.as_mut() else {
            return Ok(());
        };
        if cpu.params.len() != flat.len() {
            return Err(format!(
                "the net on the graphics card has {} parameters, the CPU net {}",
                flat.len(),
                cpu.params.len()
            ));
        }
        cpu.params = flat;
        Ok(())
    })
}

/// Steps on the graphics card until `steps` are done or `max_ms` has passed (at least one step), then brings the CPU net up to date.
/// Every step is one small submission that is waited for (its loss is read back), so the card never holds more than one step.
async fn gpu_steps(
    steps: usize,
    max_ms: f64,
    shuffled: bool,
    label: &str,
) -> Result<usize, String> {
    while GPU_BUSY.with(|b| b.replace(true)) {
        sleep(20).await;
    }
    let r = gpu_steps_inner(steps, max_ms, shuffled, label).await;
    GPU_BUSY.with(|b| b.set(false));
    r
}

async fn gpu_steps_inner(
    steps: usize,
    max_ms: f64,
    shuffled: bool,
    label: &str,
) -> Result<usize, String> {
    let g = gpu_ready().await?;
    let t0 = now();
    let mut done = 0;
    let mut t_status = now();
    while done < steps && (done == 0 || now() - t0 < max_ms) {
        let ts = now();
        let Some(bt) = with(|l| l.next_batch(shuffled)) else {
            break;
        };
        let loss = g
            .step((&bt.input, &bt.target, &bt.mask), bt.loss, LR as f32)
            .await?;
        with(|l| {
            l.loss = loss;
            l.steps += 1;
            l.time_step(now() - ts);
        });
        done += 1;
        if !label.is_empty() && now() - t_status > 150.0 {
            status(&format!("{label}: step {done} of {steps}"), false);
            t_status = now();
        }
    }
    gpu_pull(&g).await?;
    Ok(done)
}

/// A failed GPU step is said as it is: the trainer never switches to another backend by itself.
fn gpu_failed(e: &str) {
    let msg = format!("Training on WebGPU failed: {e}");
    out(&msg);
    status(&msg, true);
}

/// Trains up to `steps` steps (or `max_ms`), giving the page back to the browser every 150 ms; the status line shows the progress.
async fn train_phase(steps: usize, max_ms: f64, shuffled: bool, label: &str) -> usize {
    if baseline_selected() {
        let m = "Learned by Baseline: nothing to train (the baseline is fitted from the collected patches). Choose Regression or Diffusion to train.";
        out(m);
        status(m, false);
        return 0;
    }
    if use_gpu() {
        return match gpu_steps(steps, max_ms, shuffled, label).await {
            Ok(n) => n,
            Err(e) => {
                gpu_failed(&e);
                0
            }
        };
    }
    let t0 = now();
    let mut done = 0;
    let mut t_yield = now();
    while done < steps && now() - t0 < max_ms {
        if with(|l| l.step(shuffled)).is_none() {
            break;
        }
        done += 1;
        if now() - t_yield > 150.0 {
            status(&format!("{label}: step {done} of {steps}"), false);
            sleep(0).await;
            t_yield = now();
        }
    }
    done
}

/// What the held-out test says, against the limits written in CLAUDE.md before the run (round 2: against the best simple baseline S).
fn verdict(
    base: &Baselines,
    random: f64,
    held: Held,
    control: Option<f64>,
    steps: usize,
) -> String {
    let trained = held.mae;
    let st = base.strict();
    let pct = |v: f64| format!("{:+.0} % against S", (v / st.max(1e-9) - 1.0) * 100.0);
    let mut s = String::new();
    s += &format!(
        "test set: {} patches, {} cells{}\n",
        base.patches,
        base.cells,
        if base.patches < MIN_TEST_PATCHES {
            "  -> INCONCLUSIVE (fewer than 20 test patches)"
        } else {
            ""
        }
    );
    s += &format!(
        "baselines: copy the far colour {:.2} · constant colour {:.2} · gain+offset {:.2} -> S = {:.2}\n",
        base.copy, base.constant, base.affine, st
    );
    s += &format!("random weights: {:.2} ({})\n", random, pct(random));
    s += &format!(
        "trained, {steps} steps: {:.2} ({})\n",
        trained,
        pct(trained)
    );
    if let Some(c) = control {
        s += &format!("control, shuffled targets: {:.2} ({})\n", c, pct(c));
    }
    let ok = |b: bool| if b { "PASS" } else { "FAIL" };
    s += &format!("L0 random worse than S: {}\n", ok(random > st));
    s += &format!(
        "L1 trained <= 0.90 x S: {}\n",
        if base.patches < MIN_TEST_PATCHES {
            "inconclusive"
        } else {
            ok(trained <= 0.9 * st)
        }
    );
    // detail (CLAUDE.md, L3): the output has about the detail of the real close-ups (colour step between neighbouring cells)
    let ratio = held.contrast / held.contrast_target.max(1e-9);
    s += &format!(
        "L3 detail: colour step between neighbouring cells {:.2} (real close-ups {:.2}) = {:.0} % -> {} (needs 50-150 %)\n",
        held.contrast,
        held.contrast_target,
        ratio * 100.0,
        ok((0.5..=1.5).contains(&ratio))
    );
    if let Some(c) = control {
        s += &format!("L2 control >= 0.98 x S: {}\n", ok(c >= 0.98 * st));
    } else {
        s += "L2: run \"Check with shuffled targets\"\n";
    }
    s
}

/// The score the random starting weights get on the current test patches.
fn random_score() -> f64 {
    with(|l| {
        let mut net = l.new_net();
        if load_weights(&mut net, &l.init_bytes).is_err() {
            return f64::NAN;
        }
        l.score(&net, SAMPLES_SCORE, STEPS_SCORE).mae
    })
}

/// The end of a clip: train on everything collected, score on the held-out patches, write the report, save the model.
pub(crate) async fn finish_clip() {
    if with(|l| l.data.n_train()) == 0 {
        out("Ground trainer: no patch with both a far and a near view was collected (the clip is too short or has no road ahead).");
        status("", false);
        return;
    }
    let done = if frozen() {
        0
    } else {
        status("Training on the clip…", false);
        train_phase(FINAL_STEPS, FINAL_MS, false, "Training on the clip").await
    };
    report(done, None).await;
}

async fn report(steps_done: usize, control: Option<f64>) {
    let text = with(|l| {
        l.evaluate(false);
        if !frozen() {
            if let Err(e) = l.save() {
                status(&format!("The model was NOT saved: {e}"), true);
            }
        }
        let held = l.held.unwrap_or_default();
        let base = l.base;
        (report_line(l), base, held)
    });
    let random = random_score();
    let v = verdict(&text.1, random, text.2, control, with(|l| l.steps));
    let full = format!(
        "{}\n{}\n(this phase: {steps_done} steps; {})",
        text.0,
        v,
        if frozen() {
            "score only: the model was not trained or saved"
        } else {
            "the model was saved in this browser"
        }
    );
    el::<web_sys::HtmlElement>("train-out").set_text_content(Some(&full));
    out(&full);
    status("", false);
    show_model();
    // paint with the final weights
    crate::render::with_grid(|g, p| with(|l| l.repaint(g, p)));
    crate::render::redraw_now();
}

/// The control of CLAUDE.md (L2): a fresh net of the same size trained as long as the real one on shuffled targets.
async fn control_run() -> Result<(), JsValue> {
    let (steps, have) = with(|l| (l.steps.max(1), l.data.n_train()));
    if have == 0 {
        out("No collected patches yet: run a clip with training on first.");
        return Ok(());
    }
    // the real net and optimizer wait while the control runs
    let (net, opt, n_steps) = with(|l| (l.net.take(), l.opt.take(), l.steps));
    let gpu = with(|l| l.gpu.take());
    let started = with(|l| {
        let mut c = l.new_net();
        load_weights(&mut c, &l.init_bytes)?;
        l.net = Some(c);
        l.opt = None;
        l.gpu = None;
        Ok::<(), String>(())
    });
    if let Err(e) = started {
        // the control must start from the weights the real net started from: without them it would prove nothing
        with(|l| {
            l.net = net;
            l.opt = opt;
            l.gpu = gpu;
        });
        out(&format!(
            "The control run could not start from the start weights: {e}"
        ));
        return Ok(());
    }
    // as many steps as the real net has had (the first round gave the control only 600)
    let done = train_phase(steps, 3.0 * FINAL_MS, true, "Control run").await;
    let c = with(|l| {
        l.net
            .as_ref()
            .map(|n| l.score(n, SAMPLES_SCORE, STEPS_SCORE).mae)
    })
    .unwrap_or(f64::NAN);
    with(|l| {
        l.net = net;
        l.opt = opt;
        l.gpu = gpu;
        l.steps = n_steps;
    });
    let tr = with(|l| {
        l.evaluate(false);
        (l.held.unwrap_or_default(), l.base)
    });
    let random = random_score();
    let text = verdict(&tr.1, random, tr.0, Some(c), with(|l| l.steps));
    let full = format!(
        "{}\n(control: {done} steps on shuffled targets, from the same random start)",
        text
    );
    el::<web_sys::HtmlElement>("train-out").set_text_content(Some(&full));
    out(&full);
    status("", false);
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------------------------
// buttons

fn click(id: &str, f: impl FnMut() + 'static) {
    let c = Closure::<dyn FnMut()>::new(f);
    el::<web_sys::HtmlElement>(id).set_onclick(Some(c.as_ref().unchecked_ref()));
    c.forget();
}

/// A setting that the trainer or the Render view's colours depend on changed (it is stored already).
pub(crate) fn setting_changed(key: &str) {
    match key {
        "trainsize" => {
            with(|_| ());
            show_model();
            status(&format!("Ground model size: {}", NAMES[size()]), false);
        }
        "trainarch" => {
            with(|l| l.paint.clear());
            show_model();
            status(
                &if baseline_selected() {
                    "Ground painted by the Baseline (gain and offset of the far colour, no network)"
                        .to_string()
                } else {
                    format!("Ground model: {}", ARCH_NAMES[arch()])
                },
                false,
            );
        }
        "train" | "train-cam" => {
            // the first time training is switched on, the Render view shows what the net paints
            if key == "train" && settings::on("train") && !settings::is_set("colour-ground") {
                settings::set("colour-ground", "learned");
                crate::sync_groups();
                setting_changed("colour-ground");
            }
            update_label();
        }
        _ => {
            let Some(seg) = key
                .strip_prefix("colour-")
                .and_then(|n| SEGMENTS.iter().position(|s| *s == n))
            else {
                return;
            };
            if settings::is(key, "learned") {
                if seg == 0 {
                    crate::render::with_grid(|g, p| with(|l| l.repaint(g, p)));
                } else {
                    // the buttons do not allow it; a stored value from elsewhere is refused loudly, not kept
                    settings::set(key, "classes");
                    status(
                        &format!(
                            "{}: Learned has no model, set back to Classes",
                            SEGMENTS[seg]
                        ),
                        true,
                    );
                    crate::sync_groups();
                }
            }
            crate::render::redraw_now();
        }
    }
}

async fn import_file() -> Result<(), JsValue> {
    let f = el::<HtmlInputElement>("ground-file");
    let Some(file) = f.files().and_then(|l| l.get(0)) else {
        return Ok(());
    };
    let buf = JsFuture::from(file.array_buffer()).await?;
    let bytes = js_sys::Uint8Array::new(&buf).to_vec();
    let msg = with(|l| {
        let mut net = l.new_net();
        match load_weights(&mut net, &bytes) {
            Ok(()) => {
                l.net = Some(net);
                l.opt = None;
                l.gpu = None;
                "Model imported from the file.".to_string()
            }
            Err(e) => format!("This file is not a {} ground model: {e}", NAMES[l.size]),
        }
    });
    f.set_value("");
    status(&msg, false);
    out(&msg);
    show_model();
    Ok(())
}

fn export_file() {
    let bytes = with(|l| l.net.as_ref().map(weights_of));
    let Some(bytes) = bytes else { return };
    let arr = js_sys::Uint8Array::from(bytes.as_slice());
    let parts = js_sys::Array::new();
    parts.push(&arr);
    if let Ok(blob) = web_sys::Blob::new_with_u8_array_sequence(&parts) {
        if let Ok(url) = web_sys::Url::create_object_url_with_blob(&blob) {
            if let Ok(a) = doc().create_element("a") {
                let _ = a.set_attribute("href", &url);
                let _ = a.set_attribute(
                    "download",
                    &format!(
                        "fsd-ground-{}{}.bpk",
                        if arch() == 1 { "diffusion-" } else { "" },
                        NAMES[size()].to_lowercase()
                    ),
                );
                if let Ok(h) = a.dyn_into::<web_sys::HtmlElement>() {
                    h.click();
                }
            }
            let _ = web_sys::Url::revoke_object_url(&url);
        }
    }
}

/// The collected patches as a file: the fixed patch set, so a later run (or another size or architecture) can be scored on the same data.
fn save_patches() {
    let bytes = with(|l| l.data.to_bytes());
    let arr = js_sys::Uint8Array::from(bytes.as_slice());
    let parts = js_sys::Array::new();
    parts.push(&arr);
    if let Ok(blob) = web_sys::Blob::new_with_u8_array_sequence(&parts) {
        if let Ok(url) = web_sys::Url::create_object_url_with_blob(&blob) {
            if let Ok(a) = doc().create_element("a") {
                let _ = a.set_attribute("href", &url);
                let _ = a.set_attribute("download", "fsd-patches.fsp");
                if let Ok(h) = a.dyn_into::<web_sys::HtmlElement>() {
                    h.click();
                }
            }
            let _ = web_sys::Url::revoke_object_url(&url);
        }
    }
    let m = format!("Patch set written: {} patches.", with(|l| l.data.len()));
    status(&m, false);
    out(&m);
}

async fn load_patches() -> Result<(), JsValue> {
    let f = el::<HtmlInputElement>("patches-file");
    let Some(file) = f.files().and_then(|l| l.get(0)) else {
        return Ok(());
    };
    let buf = JsFuture::from(file.array_buffer()).await?;
    let bytes = js_sys::Uint8Array::new(&buf).to_vec();
    let msg = with(|l| match Dataset::from_bytes(&bytes, 600, 5) {
        Ok(ds) => {
            l.data = ds;
            l.held = None;
            l.evaluate(false);
            format!(
                "Patch set loaded: {} patches ({} train, {} test, {} clips). It replaces the collected patches; the model is unchanged.",
                l.data.len(),
                l.data.n_train(),
                l.data.test_patches().len(),
                l.data.runs()
            )
        }
        Err(e) => format!("This file is not a patch set: {e}"),
    });
    f.set_value("");
    status(&msg, false);
    out(&msg);
    show_model();
    Ok(())
}

/// The snapshot a server trained: `models/ground_<size>.bpk` next to the page (the server step of the plan puts it there).
async fn load_server() -> Result<(), JsValue> {
    let s = size();
    let url = format!(
        "models/ground_{}{}.bpk",
        if arch() == 1 { "diffusion_" } else { "" },
        NAMES[s].to_lowercase()
    );
    match crate::fetch_bytes(&url).await {
        Ok(bytes) => {
            let msg = with(|l| {
                let mut net = l.new_net();
                match load_weights(&mut net, &bytes) {
                    Ok(()) => {
                        l.net = Some(net);
                        l.opt = None;
                        l.gpu = None;
                        "Latest server model loaded.".to_string()
                    }
                    Err(e) => format!("The server model does not fit this size: {e}"),
                }
            });
            status(&msg, false);
            out(&msg);
        }
        Err(_) => {
            let msg = "There is no server model yet (the server is the last step of the plan).";
            status(msg, false);
            out(msg);
        }
    }
    show_model();
    Ok(())
}

pub(crate) fn init() {
    click("train-more", || {
        crate::spawn(async {
            if with(|l| l.data.n_train()) == 0 {
                out("Nothing collected yet: play a clip or the camera with training on.");
                return Ok(());
            }
            let n = if frozen() {
                0
            } else {
                train_phase(FINAL_STEPS, FINAL_MS, false, "Training").await
            };
            report(n, None).await;
            Ok(())
        });
    });
    click("train-control", || crate::spawn(control_run()));
    click("pc-train", toggle_training);
    update_label();
    click("patches-save", save_patches);
    click("patches-load", || {
        el::<HtmlInputElement>("patches-file").click();
    });
    {
        let c = Closure::<dyn FnMut()>::new(|| crate::spawn(load_patches()));
        el::<HtmlInputElement>("patches-file").set_onchange(Some(c.as_ref().unchecked_ref()));
        c.forget();
    }
    click("ground-save", || {
        let m = match with(|l| l.save()) {
            Ok(n) => format!("Model saved in this browser ({} KB).", n / 1024 + 1),
            Err(e) => e,
        };
        status(&m, false);
        out(&m);
        show_model();
    });
    click("ground-load", || {
        let had = with(|l| {
            let st = storage();
            let Some(bytes) = st
                .as_ref()
                .and_then(|s| s.get_item(&key(l.size, l.arch)).ok().flatten())
                .and_then(|t| unb64(&t))
            else {
                return false;
            };
            let mut net = l.new_net();
            if load_weights(&mut net, &bytes).is_err() {
                return false;
            }
            l.steps = st
                .and_then(|s| {
                    s.get_item(&format!("{}-steps", key(l.size, l.arch)))
                        .ok()
                        .flatten()
                })
                .and_then(|t| t.parse().ok())
                .unwrap_or(0);
            l.saved_steps = l.steps;
            l.net = Some(net);
            l.opt = None;
            l.gpu = None;
            true
        });
        let m = if had {
            "Saved model loaded."
        } else {
            "No saved model of this size in this browser."
        };
        status(m, false);
        out(m);
        show_model();
    });
    click("ground-export", export_file);
    click("ground-import", || {
        el::<HtmlInputElement>("ground-file").click()
    });
    click("ground-server", || crate::spawn(load_server()));
    click("train-clear", || {
        with(|l| {
            l.data.clear();
            l.held = None;
            l.paint.clear();
        });
        status("Collected patches forgotten (the model stays).", false);
        el::<web_sys::HtmlElement>("train-out").set_text_content(Some("Nothing collected."));
    });
    click("ground-reset", || {
        with(|l| {
            let net = l.new_net();
            l.init_bytes = weights_of(&net);
            l.net = Some(net);
            l.opt = None;
            l.gpu = None;
            l.steps = 0;
            l.held = None;
            l.paint.clear();
        });
        status(
            "Model reset to random weights (the saved copy stays until you save again).",
            false,
        );
        show_model();
    });
    let c = Closure::<dyn FnMut()>::new(|| crate::spawn(import_file()));
    el::<HtmlInputElement>("ground-file").set_onchange(Some(c.as_ref().unchecked_ref()));
    c.forget();
    set_class("train-out", "d-none", false);
    show_model();
}
