//! The tiny ground trainer (Biff's plan, 11 Dec 2026): a small convolutional net that learns, from the far view of road and sidewalk cells,
//! what the later close-up of the same cells looks like. It trains in the page on the CPU backend (`Device::flex().autodiff()`), on data the
//! memory collects while a clip or the camera runs (`birdseye_core::learn`), and is saved, loaded, exported and imported like the depth and
//! segmentation weights (burnpack bytes). The metric and its limits are written in CLAUDE.md before the first run.
use crate::{doc, el, now, out, set_class, sleep, status, storage, win};
use birdseye_core::grid::Grid;
use birdseye_core::learn::{coverage, region, Baselines, Dataset, Score, BY_RUN_MIN, CH_IN, P};
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::PaddingConfig2d;
use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::activation::relu;
use burn::tensor::{Bytes, Device, Tensor, TensorData};
use burn_store::{BurnpackStore, ModuleSnapshot};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::HtmlInputElement;

/// Channels of the hidden layers for Tiny, Small, Medium.
const WIDTH: [usize; 3] = [8, 16, 32];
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

#[derive(Module, Debug)]
pub struct GroundNet {
    c1: Conv2d,
    c2: Conv2d,
    c3: Conv2d,
}

impl GroundNet {
    fn new(size: usize, device: &Device) -> Self {
        let w = WIDTH[size];
        let conv = |i: usize, o: usize| {
            Conv2dConfig::new([i, o], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device)
        };
        Self {
            c1: conv(CH_IN, w),
            c2: conv(w, w),
            c3: conv(w, 3),
        }
    }
    /// `x`: batch x CH_IN x h x w. The answer is the far colour plus a learned correction, so a net that has learned nothing useful is
    /// off by its random correction (the render shows noise) and not by the whole colour.
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let far = x.clone().narrow(1, 0, 3);
        let h = relu(self.c1.forward(x));
        let h = relu(self.c2.forward(h));
        far + self.c3.forward(h)
    }
}

struct Learn {
    size: usize,
    device: Device,
    net: Option<GroundNet>,
    opt: Option<ModuleOptimizer>,
    /// the weights the net started from, to score "random weights" against the same test patches
    init_bytes: Vec<u8>,
    data: Dataset,
    steps: usize,
    loss: f32,
    step_ms: f64,
    pictures: usize,
    held: Option<Score>,
    base: Baselines,
    cover: (usize, usize, usize, usize),
    paint: HashMap<(i32, i32), [u8; 3]>,
    paint_at: f64,
    clip: bool,
    saved_steps: usize,
}

thread_local! {
    static L: RefCell<Option<Learn>> = const { RefCell::new(None) };
    static GVIEW: Cell<u8> = const { Cell::new(0) };
    static SIZE: Cell<usize> = const { Cell::new(0) };
}

fn device() -> Device {
    Device::flex().autodiff()
}

fn key(size: usize) -> String {
    format!("fsd-ground-{}", NAMES[size].to_lowercase())
}

pub(crate) fn enabled() -> bool {
    crate::dev_enabled() && el::<HtmlInputElement>("sw-train").checked()
}
fn on_camera() -> bool {
    el::<HtmlInputElement>("sw-train-cam").checked()
}
pub(crate) fn size() -> usize {
    SIZE.with(Cell::get)
}
pub(crate) fn gview() -> &'static str {
    ["classes", "camera", "learned"][GVIEW.with(Cell::get) as usize]
}
pub(crate) fn group_value(g: &str) -> Option<String> {
    match g {
        "trainsize" => Some(["tiny", "small", "medium"][size()].into()),
        "gview" => Some(gview().into()),
        "trainwhere" => Some("local".into()),
        "trainseg" => Some("ground".into()),
        _ => None,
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
    let mut store = BurnpackStore::from_bytes(None);
    net.save_into(&mut store).expect("save the ground net");
    store.get_bytes().expect("pack the ground net").to_vec()
}

fn load_weights(net: &mut GroundNet, bytes: &[u8]) -> Result<(), String> {
    let mut store = BurnpackStore::from_bytes(Some(Bytes::from_bytes_vec(bytes.to_vec())));
    net.load_from(&mut store).map_err(|e| format!("{e}"))?;
    Ok(())
}

impl Learn {
    fn new(size: usize) -> Self {
        let device = device();
        let mut net = GroundNet::new(size, &device);
        let init_bytes = weights_of(&net);
        let (mut steps, mut note) = (0, "random weights");
        // a saved model of this size is loaded like the depth and segmentation weights
        if let Some(bytes) = storage()
            .and_then(|s| s.get_item(&key(size)).ok().flatten())
            .and_then(|t| unb64(&t))
        {
            if load_weights(&mut net, &bytes).is_ok() {
                steps = storage()
                    .and_then(|s| s.get_item(&format!("{}-steps", key(size))).ok().flatten())
                    .and_then(|t| t.parse().ok())
                    .unwrap_or(0);
                note = "the saved model of this browser";
            }
        }
        let _ = note;
        Self {
            size,
            device,
            net: Some(net),
            opt: None,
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
            clip: false,
            saved_steps: steps,
        }
    }

    fn params(&self) -> usize {
        self.net.as_ref().map_or(0, |n| n.num_params())
    }

    fn tensor(&self, v: Vec<f32>, shape: [usize; 4]) -> Tensor<4> {
        Tensor::<4>::from_data(TensorData::new(v, shape), &self.device)
    }

    /// One Adam step on a random batch of training patches; `shuffled`: the control run (targets of other patches).
    fn step(&mut self, shuffled: bool) -> Option<f32> {
        let (xi, xt, xm) = self.data.batch(BATCH, shuffled)?;
        let t0 = now();
        let net = self.net.take()?;
        let denom = (xm.iter().filter(|&&m| m > 0.0).count() as f32 * 3.0).max(1.0);
        let x = self.tensor(xi, [BATCH, CH_IN, P, P]);
        let t = self.tensor(xt, [BATCH, 3, P, P]);
        let m = self.tensor(xm, [BATCH, 1, P, P]);
        let out = net.forward(x);
        let loss = ((out - t).abs() * m).sum().div_scalar(denom);
        let l = loss.clone().into_scalar();
        let grads = GradientsParams::from_grads(loss.backward(), &net);
        let opt = self.opt.get_or_insert_with(|| AdamConfig::new().init());
        self.net = Some(opt.step(LR, net, grads));
        self.steps += 1;
        self.loss = l;
        let ms = now() - t0;
        self.step_ms = if self.step_ms == 0.0 {
            ms
        } else {
            self.step_ms * 0.9 + ms * 0.1
        };
        Some(l)
    }

    /// The colour error of a net on the held-out patches (0..255, clamped to the valid colours).
    fn score(&self, net: &GroundNet) -> Score {
        let tests = self.data.test_patches();
        let (mut sum, mut cells) = (0.0f64, 0usize);
        let n = P * P;
        for chunk in tests.chunks(16) {
            let b = chunk.len();
            let mut xi = Vec::with_capacity(b * CH_IN * n);
            for p in chunk {
                xi.extend_from_slice(&p.input);
            }
            let out = net
                .forward(self.tensor(xi, [b, CH_IN, P, P]))
                .into_data()
                .try_to_vec::<f32>()
                .unwrap_or_default();
            for (pi, p) in chunk.iter().enumerate() {
                for k in 0..n {
                    if p.mask[k] > 0.0 {
                        for c in 0..3 {
                            let o = out[(pi * 3 + c) * n + k].clamp(0.0, 1.0);
                            sum += ((o - p.target[c * n + k]).abs() * 255.0) as f64;
                        }
                        cells += 1;
                    }
                }
            }
        }
        Score {
            mae: if cells > 0 {
                sum / (3.0 * cells as f64)
            } else {
                0.0
            },
            patches: tests.len(),
            cells,
        }
    }

    fn evaluate(&mut self) {
        self.base = self.data.baselines();
        if let Some(net) = &self.net {
            self.held = Some(self.score(net));
        }
    }

    /// Paints the ground around the rider with the net: the colour it expects the ground to have close up.
    fn repaint(&mut self, grid: &Grid, pos: [f64; 3]) {
        let Some(net) = &self.net else { return };
        let (ci, cj) = grid.lattice_of(pos[0] as f32, pos[2] as f32);
        let (i0, j0) = (ci - PAINT / 2, cj - PAINT / 2);
        let w = PAINT as usize;
        let (input, _, _) = region(grid, (i0, j0), (w, w), false);
        let out = net
            .forward(self.tensor(input.clone(), [1, CH_IN, w, w]))
            .into_data()
            .try_to_vec::<f32>()
            .unwrap_or_default();
        let n = w * w;
        self.paint.clear();
        for y in 0..w {
            for x in 0..w {
                let k = y * w + x;
                // only where a far view exists: that is what the net was given
                if input[3 * n + k] > 0.0 {
                    let c = |ch: usize| (out[ch * n + k].clamp(0.0, 1.0) * 255.0) as u8;
                    self.paint
                        .insert((i0 + x as i32, j0 + y as i32), [c(0), c(1), c(2)]);
                }
            }
        }
        self.paint_at = now();
    }

    fn save(&mut self) -> Result<usize, String> {
        let net = self.net.as_ref().ok_or("no model")?;
        let text = b64(&weights_of(net));
        let st = storage().ok_or("the browser has no storage")?;
        st.set_item(&key(self.size), &text)
            .map_err(|_| "the browser refused to store the model (full?)".to_string())?;
        let _ = st.set_item(
            &format!("{}-steps", key(self.size)),
            &self.steps.to_string(),
        );
        self.saved_steps = self.steps;
        Ok(text.len())
    }

    fn model_line(&self) -> String {
        format!(
            "Model: {} · {} parameters · {} training steps{}",
            NAMES[self.size],
            self.params(),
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
        let s = size();
        if l.as_ref().is_none_or(|x| x.size != s) {
            *l = Some(Learn::new(s));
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
            "\nheld-out colour error: copy the far colour {:.2} · constant {:.2} · gain+offset {:.2} · this net {:.2}",
            l.base.copy, l.base.constant, l.base.affine, h.mae
        );
    }
    s
}

// ---------------------------------------------------------------------------------------------------------------------------------
// the live loop's hooks

/// A new run starts: the old patches belong to another place.
pub(crate) fn on_run_start() {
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
    if !enabled() || !(from_file || on_camera()) {
        return;
    }
    let Some((grid_ok, steps)) = crate::render::with_grid(|grid, pos| {
        with(|l| {
            l.pictures += 1;
            l.data.harvest(grid, pos[0] as f32, pos[2] as f32, 14.0);
            l.cover = coverage(grid, pos[0] as f32, pos[2] as f32, 14.0);
            let t0 = now();
            let mut done = 0;
            // at least one step, then as many as fit in the budget
            while l.data.n_train() > 0 && (done == 0 || now() - t0 < budget_ms) {
                if l.step(false).is_none() {
                    break;
                }
                done += 1;
            }
            l.evaluate();
            if gview() == "learned" && now() - l.paint_at > 1500.0 {
                l.repaint(grid, pos);
            }
            (true, done)
        })
    }) else {
        return;
    };
    let _ = grid_ok;
    let line = with(|l| report_line(l));
    el::<web_sys::HtmlElement>("train-out")
        .set_text_content(Some(&format!("{line}\n(+{steps} steps this picture)")));
    show_model();
}

/// The colour the Render view draws for a ground cell, or None to keep the class colour.
pub(crate) fn paint(tag: (i32, i32)) -> Option<[u8; 3]> {
    if gview() != "learned" {
        return None;
    }
    L.with(|l| l.borrow().as_ref().and_then(|x| x.paint.get(&tag).copied()))
}

/// A video clip ended: the page was asked to train on it (button) -> a training phase on everything collected, then the report.
pub(crate) fn clip_requested() -> bool {
    L.with(|l| l.borrow().as_ref().is_some_and(|x| x.clip))
}

pub(crate) fn request_clip(on: bool) {
    if on {
        with(|l| l.clip = true);
    } else {
        L.with(|l| {
            if let Some(x) = l.borrow_mut().as_mut() {
                x.clip = false;
            }
        });
    }
}

/// Trains up to `steps` steps (or `max_ms`), giving the page back to the browser every 150 ms; the status line shows the progress.
async fn train_phase(steps: usize, max_ms: f64, shuffled: bool, label: &str) -> usize {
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
    trained: f64,
    control: Option<f64>,
    steps: usize,
) -> String {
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
        let mut net = GroundNet::new(l.size, &l.device);
        if load_weights(&mut net, &l.init_bytes).is_err() {
            return f64::NAN;
        }
        l.score(&net).mae
    })
}

/// The end of a clip: train on everything collected, score on the held-out patches, write the report, save the model.
pub(crate) async fn finish_clip() {
    request_clip(false);
    if with(|l| l.data.n_train()) == 0 {
        out("Ground trainer: no patch with both a far and a near view was collected (the clip is too short or has no road ahead).");
        status("", false);
        return;
    }
    status("Training on the clip…", false);
    let done = train_phase(FINAL_STEPS, FINAL_MS, false, "Training on the clip").await;
    report(done, None).await;
}

async fn report(steps_done: usize, control: Option<f64>) {
    let text = with(|l| {
        l.evaluate();
        let _ = l.save();
        let trained = l.held.map_or(f64::NAN, |h| h.mae);
        let base = l.base;
        (report_line(l), base, trained)
    });
    let random = random_score();
    let v = verdict(&text.1, random, text.2, control, with(|l| l.steps));
    let full = format!(
        "{}\n{}\n(this phase: {steps_done} steps; the model was saved in this browser)",
        text.0, v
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
    with(|l| {
        let mut c = GroundNet::new(l.size, &l.device);
        let _ = load_weights(&mut c, &l.init_bytes);
        l.net = Some(c);
        l.opt = None;
    });
    let done = train_phase(steps.min(FINAL_STEPS), FINAL_MS, true, "Control run").await;
    let c = with(|l| l.net.as_ref().map(|n| l.score(n).mae)).unwrap_or(f64::NAN);
    with(|l| {
        l.net = net;
        l.opt = opt;
        l.steps = n_steps;
    });
    let tr = with(|l| {
        l.evaluate();
        (l.held.map_or(f64::NAN, |h| h.mae), l.base)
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

pub(crate) fn set_size(value: &str) {
    let s = ["tiny", "small", "medium"]
        .iter()
        .position(|v| *v == value)
        .unwrap_or(0);
    SIZE.with(|x| x.set(s));
    if let Some(st) = storage() {
        let _ = st.set_item("fsd-ground-size", value);
    }
    with(|_| ());
    show_model();
    status(&format!("Ground model size: {}", NAMES[s]), false);
}

pub(crate) fn set_gview(value: &str) {
    let g = ["classes", "camera", "learned"]
        .iter()
        .position(|v| *v == value)
        .unwrap_or(0);
    GVIEW.with(|x| x.set(g as u8));
    if let Some(st) = storage() {
        let _ = st.set_item("fsd-ground-view", value);
    }
    if value == "learned" {
        crate::render::with_grid(|g, p| with(|l| l.repaint(g, p)));
    }
    crate::render::redraw_now();
}

async fn import_file() -> Result<(), JsValue> {
    let f = el::<HtmlInputElement>("ground-file");
    let Some(file) = f.files().and_then(|l| l.get(0)) else {
        return Ok(());
    };
    let buf = JsFuture::from(file.array_buffer()).await?;
    let bytes = js_sys::Uint8Array::new(&buf).to_vec();
    let msg = with(|l| {
        let mut net = GroundNet::new(l.size, &l.device);
        match load_weights(&mut net, &bytes) {
            Ok(()) => {
                l.net = Some(net);
                l.opt = None;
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
                    &format!("fsd-ground-{}.bpk", NAMES[size()].to_lowercase()),
                );
                if let Ok(h) = a.dyn_into::<web_sys::HtmlElement>() {
                    h.click();
                }
            }
            let _ = web_sys::Url::revoke_object_url(&url);
        }
    }
}

/// The snapshot a server trained: `models/ground_<size>.bpk` next to the page (the server step of the plan puts it there).
async fn load_server() -> Result<(), JsValue> {
    let s = size();
    let url = format!("models/ground_{}.bpk", NAMES[s].to_lowercase());
    match crate::fetch_bytes(&url).await {
        Ok(bytes) => {
            let msg = with(|l| {
                let mut net = GroundNet::new(l.size, &l.device);
                match load_weights(&mut net, &bytes) {
                    Ok(()) => {
                        l.net = Some(net);
                        l.opt = None;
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
    // stored choices
    if let Some(st) = storage() {
        if let Some(v) = st.get_item("fsd-ground-size").ok().flatten() {
            SIZE.with(|x| {
                x.set(
                    ["tiny", "small", "medium"]
                        .iter()
                        .position(|n| *n == v)
                        .unwrap_or(0),
                )
            });
        }
        if let Some(v) = st.get_item("fsd-ground-view").ok().flatten() {
            GVIEW.with(|x| {
                x.set(
                    ["classes", "camera", "learned"]
                        .iter()
                        .position(|n| *n == v)
                        .unwrap_or(0) as u8,
                )
            });
        }
        for (id, k) in [("sw-train", "fsd-train"), ("sw-train-cam", "fsd-train-cam")] {
            el::<HtmlInputElement>(id)
                .set_checked(st.get_item(k).ok().flatten().as_deref() == Some("1"));
        }
    }
    for (id, k) in [("sw-train", "fsd-train"), ("sw-train-cam", "fsd-train-cam")] {
        let c = Closure::<dyn FnMut()>::new(move || {
            let on = el::<HtmlInputElement>(id).checked();
            if let Some(st) = storage() {
                let _ = st.set_item(k, if on { "1" } else { "0" });
                // the first time training is switched on, the Render view shows what the net paints
                if id == "sw-train" && on && st.get_item("fsd-ground-view").ok().flatten().is_none()
                {
                    set_gview("learned");
                    crate::sync_groups();
                }
            }
        });
        el::<HtmlInputElement>(id).set_onchange(Some(c.as_ref().unchecked_ref()));
        c.forget();
    }
    click("train-clip", || {
        if !crate::dev_enabled() {
            return;
        }
        let picked = crate::video_picked();
        if !picked {
            let m = "Pick a video first: menu, Input, Source, Video file.";
            status(m, true);
            out(m);
            return;
        }
        if crate::LIVE.with(Cell::get) {
            status("Stop the camera or the video first", true);
            return;
        }
        el::<HtmlInputElement>("sw-train").set_checked(true);
        if let Some(st) = storage() {
            let _ = st.set_item("fsd-train", "1");
        }
        request_clip(true);
        crate::choose("view", "render");
        crate::spawn(crate::live());
    });
    click("train-more", || {
        crate::spawn(async {
            if with(|l| l.data.n_train()) == 0 {
                out("Nothing collected yet: play a clip or the camera with training on.");
                return Ok(());
            }
            let n = train_phase(FINAL_STEPS, FINAL_MS, false, "Training").await;
            report(n, None).await;
            Ok(())
        });
    });
    click("train-control", || crate::spawn(control_run()));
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
                .and_then(|s| s.get_item(&key(l.size)).ok().flatten())
                .and_then(|t| unb64(&t))
            else {
                return false;
            };
            let mut net = GroundNet::new(l.size, &l.device);
            if load_weights(&mut net, &bytes).is_err() {
                return false;
            }
            l.steps = st
                .and_then(|s| s.get_item(&format!("{}-steps", key(l.size))).ok().flatten())
                .and_then(|t| t.parse().ok())
                .unwrap_or(0);
            l.saved_steps = l.steps;
            l.net = Some(net);
            l.opt = None;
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
            let net = GroundNet::new(l.size, &l.device);
            l.init_bytes = weights_of(&net);
            l.net = Some(net);
            l.opt = None;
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
    let _ = win();
}
