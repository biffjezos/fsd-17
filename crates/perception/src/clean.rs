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
use birdseye_core::cleantrain::{
    base_of, clean_whole, is_test, near_test, next_batch, report, Net, Pairs, Sample, BATCH, LR, MIN_TRAIN,
    P, RNG_START,
};
use birdseye_core::cleanwire;
use birdseye_core::convnet::Layer;
use js_sys::Uint8Array;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement, HtmlInputElement};

/// Memory for the pairs.
const BUDGET_BYTES: usize = 150 * 1024 * 1024;

struct Clean {
    pairs: Pairs,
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
    /// the training runs on the remote server (setting "cleanwhere"): this page sends pairs and takes the weights that come back
    remote: bool,
    /// the first pair (by sequence number) not yet sent to the server
    sent_to: u64,
    /// the server's own words about its training, from its last status
    server: String,
    /// the user loaded a model file (or the server's network came in): the shipped network must never replace it
    chosen: bool,
}

thread_local! {
    static C: RefCell<Clean> = RefCell::new(Clean {
        pairs: Pairs::new(BUDGET_BYTES),
        net: Net::fresh(),
        gpu: None,
        rng: RNG_START,
        loss: 0.0,
        ms_step: 0.0,
        report: String::new(),
        saved: String::new(),
        file: None,
        file_name: String::new(),
        running: false,
        alive: false,
        note: String::new(),
        remote: false,
        sent_to: 0,
        server: String::new(),
        chosen: false,
    });
    static GPU_BUSY: Cell<bool> = const { Cell::new(false) };
}

fn with<R>(f: impl FnOnce(&mut Clean) -> R) -> R {
    C.with(|c| f(&mut c.borrow_mut()))
}

/// The graphics card belongs to the cleaning trainer while it runs on it (the networks then run on the CPU).
pub(crate) fn gpu_reserved() -> bool {
    crate::webgpu() && (GPU_BUSY.with(Cell::get) || with(|c| c.running && !c.remote))
}

/// Called by the Render view for every picture: keeps the pair for training. `w` x `h`, render RGBA, depth bytes, truth RGBD.
pub fn add(w: usize, h: usize, render: &[u8], depth: &[u8], truth: &[u8], far: bool) {
    // too small for a crop (a very wide picture): not kept, the Training pairs view still shows it
    with(|c| c.pairs.add((w, h), render, depth, truth, far));
    show_counts();
}

// ---------------------------------------------------------------------------------------------------------------------------------
// preview

// ---------------------------------------------------------------------------------------------------------------------------------
// live use in the Render view (setting "cleanfill")

/// Width the net works at when it fills the Render view's gaps and the width of its training pairs: 128 px for the first network shape,
/// 192 px for the one that also reads the kind of surface.
pub(crate) fn work_w() -> usize {
    with(|c| c.net.work_w())
}

/// True when a loaded network reads the kind of surface (a drawing for the fill then carries it in alpha: `fill_gaps` makes it opaque again), so the drawing writes it into alpha (`cleantrain::alpha_of`).
pub(crate) fn needs_classes() -> bool {
    with(|c| c.net.steps > 0 && c.net.cin() > birdseye_core::cleantrain::CH_IN_V1)
}
/// The cleaning network we trained, served and kept like the depth graphs (manifest, sha256, kept in the browser): `fetch_weights`.
const SHIPPED: &str = "pkg-perception/fsd-cleaning-network.fsdclean";

thread_local! {
    static FILL_MS: Cell<f64> = const { Cell::new(0.0) };
    static LOADING: Cell<bool> = const { Cell::new(false) };
    /// the 0-step message was shown (it is shown once)
    static FILL_NOTE: Cell<bool> = const { Cell::new(false) };
    /// the "no depth output" message was shown (once)
    static NO_DEPTH_NOTE: Cell<bool> = const { Cell::new(false) };
}

/// Milliseconds the last fill took (0 = none yet).
pub(crate) fn fill_ms() -> f64 {
    FILL_MS.with(Cell::get)
}

fn has_model() -> bool {
    with(|c| c.net.steps > 0)
}

/// Loads the model for the live gap fill when none is in memory (setting switched on): the one that ships with the page, or, when the
/// training runs on the remote server (setting "cleanwhere"), the server's current network. Errors are shown; nothing else is used.
pub(crate) fn ensure_model() {
    if has_model() || LOADING.with(Cell::get) || with(|c| c.chosen || c.running) {
        return;
    }
    LOADING.with(|l| l.set(true));
    let server = server_mode();
    wasm_bindgen_futures::spawn_local(async move {
        let res = if server {
            server_weights(None).await
        } else {
            crate::fetch_weights(SHIPPED).await.map_err(|e| err_text(&e)).map(Some)
        };
        LOADING.with(|l| l.set(false));
        let from = if server { "the remote server" } else { "the page" };
        match res {
            Ok(Some(b)) => match Net::from_bytes(&b) {
                Ok(n) if server && n.steps == 0 => crate::status(
                    "Server network not trained yet. Start training.",
                    true,
                ),
                Ok(n) => {
                    let steps = n.steps;
                    // a model the user loaded (or a training that started) while this was downloading wins
                    if with(|c| c.chosen || c.running) {
                        return;
                    }
                    with(|c| {
                        c.net = n;
                        c.gpu = None;
                    });
                    crate::status(
                        &format!("Cleaning network: {steps} steps, from {from}."),
                        false,
                    );
                    crate::render::redraw();
                }
                Err(e) => crate::status(&format!("Cleaning file unusable: {e}"), true),
            },
            Ok(None) => {}
            Err(e) => crate::status(
                &format!("Cleaning network not loaded from {from}: {e}"),
                true,
            ),
        }
    });
}

/// Fills the gaps of a software-rendered picture (`px` RGBA, alpha 0 = nothing drawn; `zb` the view distance of each pixel) with the
/// cleaning network's picture, close to what was drawn. Pixels that have a surface are never changed.
///
/// Returns the filled places as geometry too (a network with a depth output): the Render view makes polygons of them, joined to the
/// surfaces around, so the hole stays closed when the camera moves.
pub(crate) fn fill_gaps(px: &mut [u8], zb: &[f32], w: usize, h: usize) -> Result<Option<FillGeom>, String> {
    if !has_model() {
        ensure_model();
        // a network the user loaded that has no training yet is not "loading": say so once, not at every drawing
        if with(|c| c.chosen || c.running) {
            return if FILL_NOTE.with(|n| n.replace(true)) {
                Ok(None)
            } else {
                Err("The loaded cleaning network has 0 steps: the fill starts when it is trained.".into())
            };
        }
        return Err("The cleaning network is still loading, or has no model.".into());
    }
    let t0 = now();
    let (layers, params) = with(|c| (c.net.layers.clone(), c.net.params.clone()));
    // a network without a depth output cannot make polygons, and holes are not painted flat: they stay open until a net with depth is trained
    if layers.last().is_some_and(|l| l.cout < 4) && !crate::settings::on("cleanseen") {
        return if NO_DEPTH_NOTE.with(|n| n.replace(true)) {
            Ok(None)
        } else {
            Err("The loaded cleaning network has no depth output, so it cannot fill holes with polygons. Holes stay open until a network with depth is trained.".into())
        };
    }
    let geom = fill_with(px, zb, w, h, &layers, &params, crate::settings::on("cleanseen"));
    FILL_MS.with(|m| m.set(now() - t0));
    Ok(geom)
}

/// What the network filled, as a grid of samples over the picture (`lw` x `lh`, the network's working size): the view distance and the
/// colour of every filled cell, and of the drawn cells next to them (so the polygons join the surfaces around the hole).
pub(crate) struct FillGeom {
    pub w: usize,
    pub h: usize,
    pub lw: usize,
    pub lh: usize,
    /// view distance (metres) of each cell, NaN where the cell is neither filled nor next to a filled one
    pub z: Vec<f32>,
    pub col: Vec<[u8; 3]>,
    pub filled: Vec<bool>,
}

/// The undrawn pixels that connect to the picture's border through undrawn pixels: the open space around the scene, which is not filled
/// (only holes inside the scene are).
fn outside(w: usize, h: usize, drawn: impl Fn(usize) -> bool) -> Vec<bool> {
    let mut out = vec![false; w * h];
    let mut todo: Vec<usize> = Vec::new();
    let push = |i: usize, out: &mut Vec<bool>, todo: &mut Vec<usize>| {
        if !out[i] && !drawn(i) {
            out[i] = true;
            todo.push(i);
        }
    };
    for x in 0..w {
        push(x, &mut out, &mut todo);
        push((h - 1) * w + x, &mut out, &mut todo);
    }
    for y in 0..h {
        push(y * w, &mut out, &mut todo);
        push(y * w + w - 1, &mut out, &mut todo);
    }
    while let Some(i) = todo.pop() {
        let (x, y) = (i % w, i / w);
        if x > 0 {
            push(i - 1, &mut out, &mut todo);
        }
        if x + 1 < w {
            push(i + 1, &mut out, &mut todo);
        }
        if y > 0 {
            push(i - w, &mut out, &mut todo);
        }
        if y + 1 < h {
            push(i + w, &mut out, &mut todo);
        }
    }
    out
}


/// `fill_gaps` without the page: the net given, no timing.
///
/// `seen`: the net's correction (its picture minus the render) is also added to pixels that already have a surface.
fn fill_with(px: &mut [u8], zb: &[f32], w: usize, h: usize, layers: &[Layer], params: &[f32], seen: bool) -> Option<FillGeom> {
    use birdseye_core::cleantrain::{alpha_of, group_of, CH_IN_V1, NGROUPS, WORK_W, WORK_W_V1};
    let fill_w = if layers[0].cin > CH_IN_V1 { WORK_W } else { WORK_W_V1 };
    let (lw, lh) = (fill_w, ((h * fill_w) as f64 / w as f64).round().max(8.0) as usize);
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
    let mut zc = vec![f32::NAN; lw * lh];
    for ly in 0..lh {
        for lx in 0..lw {
            let (x0, x1) = (lx * w / lw, ((lx + 1) * w / lw).max(lx * w / lw + 1).min(w));
            let (y0, y1) = (ly * h / lh, ((ly + 1) * h / lh).max(ly * h / lh + 1).min(h));
            let (mut n, mut tot, mut sum, mut zmin) = (0u32, 0u32, [0u32; 3], f32::INFINITY);
            let mut kinds = [0u32; NGROUPS];
            for y in y0..y1 {
                for x in x0..x1 {
                    tot += 1;
                    let o = y * w + x;
                    if px[o * 4 + 3] > 0 {
                        n += 1;
                        if let Some(g) = group_of(px[o * 4 + 3]) {
                            kinds[g] += 1;
                        }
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
                // the kind of surface most of the block shows (255 = the drawing did not say)
                let top = (0..NGROUPS).max_by_key(|&g| kinds[g]).unwrap_or(0);
                s.render[i * 4 + 3] = if kinds[top] > 0 { alpha_of(top) } else { 255 };
                s.depth[i] = (255.0 / (1.0 + zmin.max(0.0) / 8.0)) as u8;
                zc[i] = zmin;
            }
        }
    }
    let (out, dout) = birdseye_core::cleantrain::clean_whole_rgbd(layers, params, &s);
    // every hole inside the scene is filled, however large (an object hid what is behind it); the open space around the scene is not
    let open = outside(w, h, |i| px[i * 4 + 3] > 0);
    let geom = fill_geometry((w, h), (lw, lh), &has, &zc, &out, &dout, |o| px[o * 4 + 3] > 0, &open);
    // Holes are NOT painted here: a 2D picture in a hole is a smooth stand-in, not the realistic surface the network is for. A hole is
    // filled only as polygons (`geom`, drawn by the Render view) and only by a network that has a depth output; otherwise it stays open.
    // `seen` (setting "cleanseen") only corrects pixels that already have a surface.
    for y in 0..h {
        if !seen {
            break;
        }
        let fy = ((y as f32 + 0.5) * lh as f32 / h as f32 - 0.5).clamp(0.0, (lh - 1) as f32);
        let (y0, ay) = (fy.floor() as usize, fy - fy.floor());
        let y1 = (y0 + 1).min(lh - 1);
        for x in 0..w {
            let o = y * w + x;
            if px[o * 4 + 3] == 0 {
                continue;
            }
            let fx = ((x as f32 + 0.5) * lw as f32 / w as f32 - 0.5).clamp(0.0, (lw - 1) as f32);
            let (x0, ax) = (fx.floor() as usize, fx - fx.floor());
            let x1 = (x0 + 1).min(lw - 1);
            // the net's correction of this picture: its colour minus the render's, over the cells that have a render
            let corners = [(x0, y0, (1.0 - ax) * (1.0 - ay)), (x1, y0, ax * (1.0 - ay)), (x0, y1, (1.0 - ax) * ay), (x1, y1, ax * ay)];
            let wsum: f32 = corners.iter().filter(|c| has[c.1 * lw + c.0]).map(|c| c.2).sum();
            if wsum <= 1e-4 {
                continue;
            }
            for c in 0..3 {
                let d: f32 = corners
                    .iter()
                    .filter(|k| has[k.1 * lw + k.0])
                    .map(|k| (out[(k.1 * lw + k.0) * 3 + c] as f32 - s.render[(k.1 * lw + k.0) * 4 + c] as f32) * k.2)
                    .sum::<f32>()
                    / wsum;
                px[o * 4 + c] = (px[o * 4 + c] as f32 + d).clamp(0.0, 255.0) as u8;
            }
        }
    }
    // the kind of surface was only the net's input: the picture is opaque
    for o in 0..w * h {
        if px[o * 4 + 3] > 0 {
            px[o * 4 + 3] = 255;
        }
    }
    geom
}

/// The filled cells of the working grid and the drawn cells beside them, with the depth the network gave the filled ones (None without a
/// depth output or when nothing was filled). A cell is filled when the network's picture is used there (inside the scene, no surface
/// drawn at its centre).
#[allow(clippy::too_many_arguments)]
fn fill_geometry(
    (w, h): (usize, usize),
    (lw, lh): (usize, usize),
    has: &[bool],
    zc: &[f32],
    out: &[u8],
    dout: &[u8],
    drawn: impl Fn(usize) -> bool,
    open: &[bool],
) -> Option<FillGeom> {
    if dout.len() != lw * lh {
        return None;
    }
    let mut filled = vec![false; lw * lh];
    let mut z = vec![f32::NAN; lw * lh];
    let mut col = vec![[0u8; 3]; lw * lh];
    for ly in 0..lh {
        for lx in 0..lw {
            let i = ly * lw + lx;
            let (px_, py_) = (((lx * 2 + 1) * w / (2 * lw)).min(w - 1), ((ly * 2 + 1) * h / (2 * lh)).min(h - 1));
            let o = py_ * w + px_;
            let b = dout[i];
            // 255 / (1 + z / 8): a byte under 4 is farther than 500 m, i.e. the network did not say
            if !has[i] && !drawn(o) && !open[o] && b >= 4 {
                filled[i] = true;
                z[i] = (8.0 * (255.0 / b as f32 - 1.0)).clamp(0.5, 120.0);
                col[i] = [out[i * 3], out[i * 3 + 1], out[i * 3 + 2]];
            }
        }
    }
    if !filled.iter().any(|f| *f) {
        return None;
    }
    // the drawn cells beside a filled one keep their own depth and colour: the polygons join there
    let mut ring = vec![false; lw * lh];
    for ly in 0..lh {
        for lx in 0..lw {
            if !filled[ly * lw + lx] {
                continue;
            }
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let (nx, ny) = (lx as i32 + dx, ly as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= lw as i32 || ny >= lh as i32 {
                        continue;
                    }
                    let n = ny as usize * lw + nx as usize;
                    if has[n] && zc[n].is_finite() {
                        ring[n] = true;
                    }
                }
            }
        }
    }
    for i in 0..lw * lh {
        if ring[i] {
            z[i] = zc[i];
            // the colour of the picture where the cell is drawn: the net's picture there is its own copy of it
            col[i] = [out[i * 3], out[i * 3 + 1], out[i * 3 + 2]];
        }
    }
    Some(FillGeom {
        w,
        h,
        lw,
        lh,
        z,
        col,
        filled,
    })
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
            .pairs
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
    rows.extend(c.pairs.samples.iter().rev().find(|s| !near_test(s.seq)));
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
            t.extend_from_slice(&[s.truth[i * 4], s.truth[i * 4 + 1], s.truth[i * 4 + 2], 255]);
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
// training on the remote server (setting "cleanwhere" = server)
//
// This page sends its pairs (`cleanwire`, lossless) to the server, which trains the network (`crates/server/src/trainer.rs`, the same
// `cleantrain` code) and keeps it. Every few seconds the page asks how far the server is; when the server has more steps than this page's
// network, the weights are fetched and replace the local network, and the Render view is drawn again with them. The address and the token
// are the Compute settings' (Server address, Token). No local training runs meanwhile, and nothing is trained locally if the server
// cannot be reached: the error is shown and the same server is tried again every second.

fn server_mode() -> bool {
    settings::is("cleanwhere", "server")
}

async fn srv(method: &str, path: &str, body: Option<&[u8]>) -> Result<web_sys::Response, String> {
    crate::remote::request(method, path, body)
        .await
        .map_err(|e| err_text(&e))
}

async fn body_bytes(r: web_sys::Response) -> Result<Vec<u8>, String> {
    let b = JsFuture::from(r.array_buffer().map_err(|e| err_text(&e))?)
        .await
        .map_err(|e| err_text(&e))?;
    Ok(Uint8Array::new(&b).to_vec())
}

async fn body_text(r: web_sys::Response) -> Result<String, String> {
    Ok(String::from_utf8_lossy(&body_bytes(r).await?).into_owned())
}

/// The server's network file; `have` = the step count this page already has (None = always), `Ok(None)` = the server has nothing newer.
async fn server_weights(have: Option<u64>) -> Result<Option<Vec<u8>>, String> {
    let path = match have {
        Some(h) => format!("/v1/train/weights?have={h}"),
        None => "/v1/train/weights".to_string(),
    };
    let r = srv("GET", &path, None).await?;
    if r.status() == 204 {
        return Ok(None);
    }
    body_bytes(r).await.map(Some)
}

/// Reads the server's status JSON into the page's fields; returns the server's step count.
fn take_status(text: &str) -> Result<u64, String> {
    let j = js_sys::JSON::parse(text).map_err(|_| format!("the server's training status is not JSON: {text}"))?;
    let num = |k: &str| get(&j, k).as_f64().unwrap_or(0.0);
    let txt = |k: &str| get(&j, k).as_string().unwrap_or_default();
    let steps = num("steps") as u64;
    let running = get(&j, "running").as_bool().unwrap_or(false);
    with(|c| {
        c.loss = num("loss") as f32;
        c.ms_step = num("ms_step");
        c.report = txt("report");
        c.server = format!(
            "server: {} · step {} · {} pairs ({} for training, {} held out, {:.0} MB) · {} received since it started{}{}",
            if running { "training" } else { "not training" },
            steps,
            num("pairs"),
            num("trainable"),
            num("held_out"),
            num("ring_mb"),
            num("received"),
            if txt("note").is_empty() { String::new() } else { format!("\n{}", txt("note")) },
            if txt("saved").is_empty() { String::new() } else { format!("\n{}", txt("saved")) },
        );
    });
    Ok(steps)
}

/// Sends the pairs the server has not got yet (at most three per request); returns whether it sent any.
async fn upload() -> Result<bool, String> {
    let (body, last) = with(|c| -> Result<(Vec<u8>, Option<u64>), String> {
        let mut body = Vec::new();
        let mut last = None;
        let mut n = 0;
        for s in c.pairs.samples.iter().filter(|s| s.seq >= c.sent_to) {
            body.extend(cleanwire::encode(s.far, (s.w, s.h), &s.render, &s.depth, &s.truth)?);
            last = Some(s.seq);
            n += 1;
            if n == 3 {
                break;
            }
        }
        Ok((body, last))
    })?;
    let Some(last) = last else {
        return Ok(false);
    };
    let r = srv("POST", "/v1/train/pairs", Some(&body)).await?;
    take_status(&body_text(r).await?)?;
    with(|c| c.sent_to = last + 1);
    Ok(true)
}

/// Asks for the server's status; fetches and uses the weights when the server is ahead.
async fn poll(last_write: &mut u64) -> Result<(), String> {
    let r = srv("GET", "/v1/train/status", None).await?;
    let steps = take_status(&body_text(r).await?)?;
    let mine = with(|c| c.net.steps);
    if steps > mine {
        if let Some(b) = server_weights(Some(mine)).await? {
            let n = Net::from_bytes(&b).map_err(|e| format!("the server's network is not usable: {e}"))?;
            let got = n.steps;
            with(|c| {
                c.net = n;
                c.chosen = true;
                c.gpu = None;
                preview(c, &c.net.params);
            });
            crate::render::redraw();
            if with(|c| c.file.is_some()) && got.saturating_sub(*last_write) >= save_every() {
                *last_write = got;
                if let Err(e) = write_file(b).await {
                    with(|c| c.note = format!("THE MODEL WAS NOT SAVED to the local file: {e}"));
                }
            }
        }
    }
    Ok(())
}

async fn server_run() {
    if with(|c| std::mem::replace(&mut c.alive, true)) {
        return;
    }
    let started: Result<(), String> = async {
        // the server trains what THIS page has (the loaded file or the fresh network), never a network of its own from an earlier run:
        // stop whatever it is doing, replace its network with ours, then start
        // an old server cannot hold this network: say so before sending anything
        let cin = with(|c| c.net.cin());
        let info = srv("GET", "/v1/info", None).await?;
        let info = js_sys::JSON::parse(&body_text(info).await?).map_err(|_| "the server's /v1/info is not JSON".to_string())?;
        let inputs = js_sys::Reflect::get(&info, &"clean_inputs".into()).ok().map(|v| js_sys::Array::from(&v)).map(|a| a.iter().filter_map(|v| v.as_f64()).collect::<Vec<_>>()).unwrap_or_default();
        let build = js_sys::Reflect::get(&info, &"build".into()).ok().and_then(|v| v.as_string()).unwrap_or_else(|| "unknown".into());
        let wire = js_sys::Reflect::get(&info, &"clean_wire".into()).ok().and_then(|v| v.as_f64()).unwrap_or(1.0);
        if wire != f64::from(birdseye_core::cleanwire::VERSION) {
            return Err(format!(
                "this server (build {build}) takes training pairs in format {wire}, this page sends format {}: start a new instance from the newest image",
                birdseye_core::cleanwire::VERSION
            ));
        }
        if !inputs.contains(&(cin as f64)) {
            return Err(format!(
                "this server (build {build}) is too old for the network loaded here ({cin} inputs): start a new instance from the newest image (ghcr.io/<owner>/fsd-server:latest, tags are the commit ids)"
            ));
        }
        let r = srv("POST", "/v1/train/control?run=0", None).await?;
        take_status(&body_text(r).await?)?;
        let bytes = with(|c| c.net.to_bytes());
        let r = srv("PUT", "/v1/train/weights", Some(&bytes)).await?;
        take_status(&body_text(r).await?).map_err(|e| format!("the server did not take this network: {e}"))?;
        let r = srv("POST", "/v1/train/control?run=1", None).await?;
        take_status(&body_text(r).await?)?;
        Ok(())
    }
    .await;
    if let Err(e) = started {
        with(|c| {
            c.running = false;
            c.remote = false;
            c.alive = false;
            c.note = format!("The server did not start the training: {e}");
        });
        crate::status(&format!("Server did not start training: {e}"), true);
        set_button();
        show_counts();
        return;
    }
    let mut last_poll = 0.0;
    let mut last_write = with(|c| c.net.steps);
    while with(|c| c.running) {
        // a failure is shown and the same server is asked again a second later: nothing else trains in its place
        let step: Result<bool, String> = async {
            let sent = upload().await?;
            if now() - last_poll > 4000.0 {
                poll(&mut last_write).await?;
                last_poll = now();
            }
            Ok(sent)
        }
        .await;
        match step {
            Ok(sent) => {
                with(|c| c.note.clear());
                show_counts();
                sleep(if sent { 0 } else { 1000 }).await;
            }
            Err(e) => {
                with(|c| c.note = format!("The remote server: {e}. Trying again in a second."));
                show_counts();
                sleep(1000).await;
            }
        }
    }
    // stopped: tell the server (it writes its weights), take what it has
    let end: Result<(), String> = async {
        let r = srv("POST", "/v1/train/control?run=0", None).await?;
        take_status(&body_text(r).await?)?;
        poll(&mut last_write).await?;
        if with(|c| c.file.is_some()) {
            let bytes = with(|c| c.net.to_bytes());
            write_file(bytes).await?;
        }
        Ok(())
    }
    .await;
    with(|c| {
        c.remote = false;
        c.alive = false;
        c.note = match &end {
            Ok(()) => "Stopped. The server keeps its network; this page has the latest weights.".into(),
            Err(e) => format!("Stopped, but the server could not be reached to finish: {e}"),
        };
    });
    if let Err(e) = end {
        crate::status(&format!("Cleaning network: {e}"), true);
    }
    set_button();
    show_counts();
}

/// Puts a network file onto the server (the user loaded a model file while the training runs there).
async fn put_model(bytes: Vec<u8>) {
    match srv("PUT", "/v1/train/weights", Some(&bytes)).await {
        Ok(r) => match body_text(r).await.and_then(|t| take_status(&t)) {
            Ok(steps) => set_note(&format!("The server now has this model (step {steps}).")),
            Err(e) => set_note(&format!("The server answered, but: {e}")),
        },
        Err(e) => set_note(&format!("The server did not take the model: {e}")),
    }
}

/// The setting changed: a running training is stopped (it would otherwise go on in the other place).
pub(crate) fn where_changed() -> bool {
    let was = with(|c| c.running);
    if was {
        stop();
    }
    show_counts();
    was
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
    let Some((x, t, m)) = with(|c| {
        let cin = (c.net.cin(), c.net.layers.last().map_or(3, |l| l.cout));
        next_batch(&c.pairs, &mut c.rng, cin)
    }) else {
        return Ok(false);
    };
    let t0 = now();
    let on_card = crate::local_card();
    let kind = with(|c| c.net.loss());
    let loss = if on_card {
        let g = gpu_ready().await?;
        GPU_BUSY.with(|b| b.set(true));
        let r = g.step((&x, &t, &m), kind, LR).await;
        GPU_BUSY.with(|b| b.set(false));
        r?
    } else {
        // counts the step itself
        with(|c| c.net.train_step((&x, &t, &m), LR))
    };
    with(|c| {
        if on_card {
            c.net.steps += 1;
        }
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
    let (text, bytes, steps) = with(|c| {
        let text = report(&c.pairs, &c.net);
        preview(c, &c.net.params);
        (text, c.net.to_bytes(), c.net.steps)
    });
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
                    let train = c.pairs.counts().2;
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
        crate::status(&format!("Training stopped: {e}"), true);
    } else if let Err(e) = checkpoint("stopped").await {
        with(|c| c.note = e.clone());
        crate::status(&e, true);
    }
    with(|c| c.alive = false);
    set_button();
    show_counts();
}

fn start() {
    if server_mode() {
        if with(|c| c.running || c.alive) {
            return;
        }
        with(|c| {
            c.running = true;
            c.remote = true;
            c.note = "Asking the server to train…".into();
        });
        set_button();
        show_counts();
        wasm_bindgen_futures::spawn_local(server_run());
        return;
    }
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
        let total = c.pairs.samples.len();
        let test = c.pairs.samples.iter().filter(|s| is_test(s.seq)).count();
        let train = c.pairs.counts().2;
        let mut s = format!(
            "{} pairs collected ({:.0} MB), {} for training, {} held out · {} · step {} · loss {:.4}{}\n",
            total,
            c.pairs.bytes as f64 / 1e6,
            train,
            test,
            if c.running {
                if c.remote { "training on the remote server" } else if crate::local_card() { "training on the graphics card" } else { "training on the CPU" }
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
            if server_mode() {
                "save file: none chosen (optional: the server keeps the network)\n".to_string()
            } else {
                "save file: none chosen\n".to_string()
            }
        };
        if !c.server.is_empty() && server_mode() {
            s += &format!("{}\n", c.server);
        }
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
                c.chosen = true;
                c.gpu = None;
                c.loss = 0.0;
                // the loaded model scored on the held-out pairs collected so far (so two files can be compared on the same pairs)
                c.report = format!(
                    "Loaded model, trained for {steps} steps, on the held-out pairs collected so far:\n{}",
                    report(&c.pairs, &c.net)
                );
            });
            if server_mode() {
                set_note(&format!("Model loaded (trained for {steps} steps). Sending it to the server…"));
                let b = bytes.to_vec();
                wasm_bindgen_futures::spawn_local(put_model(b));
                crate::render::redraw();
                return;
            }
            set_note(&format!(
                "Model loaded (trained for {steps} steps). The optimizer's memory starts fresh. Choose the save file (the same one to keep going, or a new one), then Start training."
            ));
            show_counts();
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
                c.pairs.clear();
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
mod fill_tests {
    use super::*;

    /// A drawn blob (ellipse) on a 1600 x 900 picture with the shipped net, as `fill_gaps` sees a render.
    fn blob() -> (Vec<u8>, Vec<f32>, usize, usize) {
        let (w, h) = (1600usize, 900usize);
        let mut px = vec![0u8; w * h * 4];
        let zb = vec![10.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = ((x as f32 - 800.0) / 380.0, (y as f32 - 450.0) / 230.0);
                if dx * dx + dy * dy < 1.0 {
                    let o = (y * w + x) * 4;
                    px[o] = (60 + y / 8) as u8;
                    px[o + 1] = (90 + x / 20) as u8;
                    px[o + 2] = 140;
                    px[o + 3] = 255;
                }
            }
        }
        (px, zb, w, h)
    }

    // Biff: the open space around the scene is not to be filled (it was a grey halo that shows nothing). Limit: with a blob in the open
    // picture no pixel that was undrawn changes, and no drawn pixel changes either (`seen` is off).
    #[test]
    fn the_open_space_around_the_scene_stays_empty() {
        let net = birdseye_core::cleantrain::Net::from_bytes(include_bytes!(
            "../../../web/trained/fsd-cleaning-network.fsdclean"
        ))
        .expect("shipped model");
        let (mut px, zb, w, h) = blob();
        let before = px.clone();
        fill_with(&mut px, &zb, w, h, &net.layers, &net.params, false);
        assert_eq!(before, px, "something changed although the blob has no enclosed hole");
    }
}

#[cfg(test)]
mod hole_tests {
    use super::fill_with;

    // The fill's geometry: the cells of a hole inside the scene get the network's depth and colour and the drawn cells beside them keep
    // their own (the join); cells of the open space around the scene are not filled; a network without a depth gives none.
    #[test]
    fn the_geometry_has_the_hole_and_a_ring_of_drawn_cells() {
        let (w, h, lw, lh) = (40usize, 24usize, 20usize, 12usize);
        let drawn = |o: usize| {
            let (x, y) = (o % w, o / w);
            // drawn everywhere except a hole (x 14..26, y 8..16) and the outside strip at the top (y < 3)
            y >= 3 && !((14..26).contains(&x) && (8..16).contains(&y))
        };
        let open = super::outside(w, h, drawn);
        let mut has = vec![false; lw * lh];
        let mut zc = vec![f32::NAN; lw * lh];
        for ly in 0..lh {
            for lx in 0..lw {
                if drawn(((ly * 2 + 1) * h / (2 * lh)) * w + (lx * 2 + 1) * w / (2 * lw)) {
                    has[ly * lw + lx] = true;
                    zc[ly * lw + lx] = 6.0;
                }
            }
        }
        let out = vec![100u8; lw * lh * 3];
        let dout = vec![255u8 / 2; lw * lh]; // 255 / (1 + z / 8) = 127: z = 8 m
        let g = super::fill_geometry((w, h), (lw, lh), &has, &zc, &out, &dout, drawn, &open).expect("a hole was filled");
        let filled = g.filled.iter().filter(|f| **f).count();
        assert_eq!(filled, 6 * 4, "hole cells x 7..13, y 4..8");
        assert!(g.filled.iter().zip(&g.z).all(|(f, z)| !*f || (7.9..8.2).contains(z)));
        // ring cells are drawn ones with their own depth, none of the far corner
        let ring = g.z.iter().zip(&g.filled).filter(|(z, f)| z.is_finite() && !**f).count();
        assert!(ring > 20 && ring < 60, "ring {ring}");
        assert!(g.z[0].is_nan() && g.z[lw * lh - 1].is_nan());
        // the outside strip is not filled
        assert!(!g.filled[..lw * 2].iter().any(|f| *f));
        // no depth output: no geometry
        assert!(super::fill_geometry((w, h), (lw, lh), &has, &zc, &out, &[], drawn, &open).is_none());
    }

    // Biff (13 Dec 2026): no flat 2D fill, holes stay open until a trained network with a depth output fills them with polygons.
    // Limit: with the shipped network (no depth output) a drawn picture with a 70 x 50 pixel hole keeps every hole pixel undrawn, no
    // drawn pixel changes, and no geometry comes back.
    #[test]
    fn a_hole_stays_open_without_a_network_that_has_depth() {
        let net = birdseye_core::cleantrain::Net::from_bytes(include_bytes!(
            "../../../web/trained/fsd-cleaning-network.fsdclean"
        ))
        .expect("shipped model");
        let (w, h) = (200, 120);
        let mut px = vec![0u8; w * h * 4];
        for o in 0..w * h {
            let (x, y) = (o % w, o / w);
            let hole = (65..135).contains(&x) && (35..85).contains(&y);
            if !hole {
                px[o * 4..o * 4 + 4].copy_from_slice(&[120, 110, 90, 255]);
            }
        }
        let zb = vec![5.0f32; w * h];
        let before = px.clone();
        let geom = fill_with(&mut px, &zb, w, h, &net.layers, &net.params, false);
        assert!(geom.is_none(), "a network without depth made geometry");
        assert_eq!(before, px, "a pixel changed: the hole must stay open");
    }
}

#[cfg(test)]
mod outside_tests {
    use super::outside;

    #[test]
    fn only_the_open_space_around_the_scene_counts_as_outside() {
        // a 12 x 12 picture with a drawn ring (a frame) and a hole in its middle
        let (w, h) = (12, 12);
        let drawn = |i: usize| {
            let (x, y) = (i % w, i / w);
            (3..=8).contains(&x) && (3..=8).contains(&y) && !((5..=6).contains(&x) && (5..=6).contains(&y))
        };
        let o = outside(w, h, drawn);
        assert!(o[0] && o[w * h - 1] && o[2 * w + 2], "the space around the frame is outside");
        assert!(!o[5 * w + 5], "a hole enclosed by drawn pixels is not outside");
        assert!(!o[3 * w + 3], "drawn pixels are never outside");
        // a gap in the frame opens the hole to the outside
        let open = |i: usize| drawn(i) && i != 3 * w + 5 && i != 4 * w + 5;
        assert!(outside(w, h, open)[5 * w + 5]);
    }
}
