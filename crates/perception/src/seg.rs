//! Segmentation on the Perception page: SegFormer-B0 trained on Cityscapes (19 street classes), run by the page's own network engine
//! (`net`) on the CPU or WebGPU. Two sizes (192x384, 384x768), each for landscape and portrait pictures: one ONNX file, planned
//! for each input size.

use crate::*;
use std::collections::HashMap;

const WEIGHTS: &str = "segformer_cityscapes_b0.onnx";

/// (name, landscape height, landscape width) of the size tiers. The portrait network is the same size turned around.
const TIERS: [(&str, usize, usize); 2] = [("192x384", 192, 384), ("384x768", 384, 768)];

pub const CLASSES: [&str; 19] = [
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
];

/// The standard Cityscapes colours.
const COLOURS: [[u8; 3]; 19] = [
    [128, 64, 128],
    [244, 35, 232],
    [70, 70, 70],
    [102, 102, 156],
    [190, 153, 153],
    [153, 153, 153],
    [250, 170, 30],
    [220, 220, 0],
    [107, 142, 35],
    [152, 251, 152],
    [70, 130, 180],
    [220, 20, 60],
    [255, 0, 0],
    [0, 0, 142],
    [0, 0, 70],
    [0, 60, 100],
    [0, 80, 100],
    [0, 0, 230],
    [119, 11, 32],
];

struct SegState {
    /// the places the networks were made for (`backend_name`)
    backend: &'static str,
    /// None when the networks run on the remote server (nothing is downloaded)
    weights: Option<std::rc::Rc<crate::net::Weights>>,
    nets: HashMap<(usize, bool), std::sync::Arc<crate::net::Net>>,
}

thread_local! {
    static SEG: RefCell<Option<SegState>> = const { RefCell::new(None) };
    static LOADING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Where the passes of the segmentation network of the chosen size go (the net of the last picture's orientation).
pub fn placement() -> Option<String> {
    SEG.with(|s| {
        s.borrow().as_ref().and_then(|st| {
            let mut lines: Vec<_> = st
                .nets
                .iter()
                .map(|((t, portrait), n)| {
                    format!(
                        "{} {}: {}",
                        TIERS[*t].0,
                        if *portrait { "portrait" } else { "landscape" },
                        n.describe()
                    )
                })
                .collect();
            lines.sort();
            (!lines.is_empty()).then(|| lines.join("\n"))
        })
    })
}

/// Drops the loaded network (the backend changed).
pub fn reset() {
    SEG.with(|s| *s.borrow_mut() = None);
}

/// The chosen size (the setting `segsize`): an index into `TIERS`, 0 = 192x384, 1 = 384x768.
pub fn tier() -> usize {
    crate::settings::index("segsize").min(TIERS.len() - 1)
}

pub fn tier_name() -> &'static str {
    TIERS[tier()].0
}

fn segout(text: &str) {
    el::<web_sys::HtmlElement>("pc-segout").set_text_content(Some(text));
    if !LIVE.with(Cell::get) {
        status(text.lines().next().unwrap_or(""), false);
    }
}

/// Loads the weights once: a second caller waits for the load that is running instead of downloading again.
async fn load_weights() -> Result<(), JsValue> {
    while LOADING.with(Cell::get) {
        crate::sleep(100).await;
    }
    if loaded() {
        return Ok(());
    }
    LOADING.with(|b| b.set(true));
    let r = load_weights_now().await;
    LOADING.with(|b| b.set(false));
    r
}

async fn load_weights_now() -> Result<(), JsValue> {
    let t0 = now();
    if crate::remote::wanted() {
        segout("Contacting the server…");
        let line = crate::remote::check().await?;
        stats::with(|s| s.seg_load = format!("{:.0} ms (remote server)", now() - t0));
        segout(&format!("Segmentation runs on the remote server: {line}"));
        SEG.with(|s| {
            *s.borrow_mut() = Some(SegState {
                backend: crate::backend_name(),
                weights: None,
                nets: HashMap::new(),
            })
        });
        return Ok(());
    }
    segout("Downloading the segmentation network (about 15 MB)…");
    let model = crate::net::fetch_model(WEIGHTS).await?;
    segout(&format!(
        "Segmentation network read ({:.0} ms).",
        now() - t0
    ));
    stats::with(|s| s.seg_load = format!("{:.0} ms", now() - t0));
    SEG.with(|s| {
        *s.borrow_mut() = Some(SegState {
            backend: crate::backend_name(),
            weights: Some(std::rc::Rc::new(model)),
            nets: HashMap::new(),
        })
    });
    Ok(())
}

/// Whether the weights for the chosen backend are already loaded.
pub fn loaded() -> bool {
    let backend = crate::backend_name();
    SEG.with(|s| s.borrow().as_ref().is_some_and(|x| x.backend == backend))
}

/// Makes sure the weights are loaded for the chosen backend.
pub async fn ready() -> Result<(), JsValue> {
    load_weights().await
}

/// One segmentation result: a class index per pixel at 1/4 of the network input.
pub struct Seg {
    pub label: Vec<u8>,
    pub ow: usize,
    pub oh: usize,
    /// network input size, height then width
    pub ih: usize,
    pub iw: usize,
    /// time spent building the network (0 when it was already built)
    pub build_ms: f64,
    /// time of the forward pass including readback
    pub ms: f64,
}

/// Makes sure the network of this tier and orientation is planned and built (the weights must be loaded). True when it was built now.
async fn ensure_net(tier: usize, portrait: bool) -> Result<bool, JsValue> {
    let (lh, lw) = (TIERS[tier].1, TIERS[tier].2);
    let (ih, iw) = if portrait { (lw, lh) } else { (lh, lw) };
    let (needed, weights) = SEG.with(|s| {
        let s = s.borrow();
        let st = s.as_ref().ok_or("segmentation weights are not loaded")?;
        Ok::<_, JsValue>((!st.nets.contains_key(&(tier, portrait)), st.weights.clone()))
    })?;
    if !needed {
        return Ok(false);
    }
    let net = match weights {
        Some(weights) => crate::net::Net::new(
            &weights,
            vec![1, 3, ih, iw],
            crate::webgpu(),
            crate::cpu_place(),
        )
        .await
        .map_err(|e| JsValue::from_str(&format!("{WEIGHTS} at {ih}x{iw}: {}", err_text(&e))))?,
        // the remote server runs it: only the name and the size of the picture it takes are needed here
        None => crate::net::Net::remote(
            crate::remote::Spec {
                kind: birdseye_core::fsdp::Kind::Seg,
                name: format!("{ih}x{iw}"),
                w: iw,
                h: ih,
            },
            vec![1, 3, ih, iw],
        ),
    };
    SEG.with(|s| {
        if let Some(st) = s.borrow_mut().as_mut() {
            st.nets.insert((tier, portrait), net);
        }
    });
    Ok(true)
}

/// Builds the network for the screen's orientation right after the weights are loaded, so it is ready (and, with WebGPU, tested in the
/// background) before the first picture.
pub async fn prepare(portrait: bool) -> Result<(), JsValue> {
    ensure_net(tier(), portrait).await.map(|_| ())
}

/// Time of one pass of the chosen size on this machine (any orientation that is built).
pub async fn bench_ms() -> Result<Option<f64>, JsValue> {
    let t = tier();
    let net = SEG.with(|s| {
        s.borrow().as_ref().and_then(|st| {
            st.nets
                .iter()
                .find(|((x, _), _)| *x == t)
                .map(|(_, n)| n.clone())
        })
    });
    match net {
        Some(n) => n.bench_ms().await.map(Some),
        None => Ok(None),
    }
}

/// Runs the chosen tier once on an RGBA picture. `ready()` must have been awaited.
pub async fn infer(w: usize, h: usize, rgba: &[u8]) -> Result<Seg, JsValue> {
    let tier = tier();
    let portrait = h > w;
    let (lh, lw) = (TIERS[tier].1, TIERS[tier].2);
    let (ih, iw) = if portrait { (lw, lh) } else { (lh, lw) };
    // build the network for this tier and orientation once
    let t_build = now();
    let built = ensure_net(tier, portrait).await?;
    let build_ms = if built { now() - t_build } else { 0.0 };
    let mut input_chw = hmmly_image::resize::rgba_to_planar_area(w, h, rgba, iw, ih)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    for c in 0..3 {
        for v in &mut input_chw[c * iw * ih..(c + 1) * iw * ih] {
            *v = (*v - MEAN[c]) / STD[c];
        }
    }
    let t0 = now();
    let net = SEG
        .with(|s| {
            s.borrow()
                .as_ref()
                .and_then(|st| st.nets.get(&(tier, portrait)).cloned())
        })
        .ok_or("the segmentation network was reset while it ran")?;
    // on the remote server the answer is the class map itself; here it is the logits and the argmax is taken below
    let (logits, remote_label) = if net.is_remote() {
        (Vec::new(), Some(net.remote_labels(&input_chw).await?))
    } else {
        (net.run(input_chw).await?, None)
    };
    let ms = now() - t0;
    stats::with(|s| {
        s.seg.add(ms);
        if build_ms > 0.0 {
            s.seg_build_ms = build_ms;
        }
    });
    // argmax per pixel at 1/4 of the input
    let (oh, ow) = (ih / 4, iw / 4);
    let n = oh * ow;
    let label = match remote_label {
        Some(l) => l,
        None => {
            let mut label = vec![0u8; n];
            for (i, l) in label.iter_mut().enumerate() {
                let mut best = (f32::MIN, 0usize);
                for c in 0..19 {
                    let v = logits[c * n + i];
                    if v > best.0 {
                        best = (v, c);
                    }
                }
                *l = best.1 as u8;
            }
            label
        }
    };
    Ok(Seg {
        label,
        ow,
        oh,
        ih,
        iw,
        build_ms,
        ms,
    })
}

/// "road 44 %, vegetation 18 %, ..." for the classes over 0.5 % of the picture.
pub fn shares(label: &[u8]) -> String {
    let n = label.len();
    let mut count = [0usize; 19];
    for l in label {
        count[*l as usize] += 1;
    }
    let mut order: Vec<usize> = (0..19).filter(|c| count[*c] * 200 > n).collect();
    order.sort_by_key(|c| std::cmp::Reverse(count[*c]));
    order
        .iter()
        .map(|c| {
            format!(
                "{} {:.0} %",
                CLASSES[*c],
                100.0 * count[*c] as f64 / n as f64
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

pub async fn run() -> Result<(), JsValue> {
    let input: HtmlInputElement = el("pc-file");
    let file = input
        .files()
        .and_then(|f| f.get(0))
        .ok_or("Choose an image or a video first.")?;
    close_settings();
    ready().await?;
    segout("Reading the picture…");
    let (w, h, rgba, cut_note) = load_picture(&file, 1024.0).await?;
    let tier = tier();
    let mut log = format!("{cut_note}\n{} · {}\n", TIERS[tier].0, backend_name());
    let mut times = vec![];
    let mut last = None;
    for k in 0..3 {
        let r = infer(w, h, &rgba).await?;
        if r.build_ms > 0.0 {
            log += &format!("network built in {:.0} ms\n", r.build_ms);
        }
        times.push(r.ms);
        segout(&format!(
            "{log}run {}{}: {:.0} ms",
            k + 1,
            if k == 0 { " (includes warm-up)" } else { "" },
            r.ms
        ));
        last = Some(r);
        sleep(10).await;
    }
    let r = last.expect("three runs");
    let warm = times[1..].iter().cloned().fold(f64::MAX, f64::min);
    segout(&format!(
        "{log}runs: {}\nwarm run {warm:.0} ms (network input {} high x {} wide)\nclasses over 0.5 % of the picture: {}\n(colours: the usual Cityscapes ones; road purple, sidewalk pink, building grey, vegetation green, sky blue, person red, car dark blue)",
        times.iter().map(|t| format!("{t:.0} ms")).collect::<Vec<_>>().join(", "),
        r.ih,
        r.iw,
        shares(&r.label)
    ));
    draw_overlay(&r.label, r.ow, r.oh, w, h, &rgba)?;
    let shares = shares(&r.label);
    let top: Vec<&str> = shares.split(", ").take(3).collect();
    after_file(
        1,
        &format!("segmentation {warm:.0} ms · {}", top.join(", ")),
    );
    Ok(())
}

/// The picture with the class colours blended over it.
pub fn draw_overlay(
    label: &[u8],
    ow: usize,
    oh: usize,
    w: usize,
    h: usize,
    rgba: &[u8],
) -> Result<(), JsValue> {
    let scale = (640.0 / w as f64).min(1.0);
    let (dw, dh) = (
        ((w as f64 * scale) as u32).max(1),
        ((h as f64 * scale) as u32).max(1),
    );
    // the picture itself
    let (_c, ctx) = canvas("pc-segview", dw, dh)?;
    let small = doc()
        .create_element("canvas")?
        .dyn_into::<HtmlCanvasElement>()?;
    small.set_width(w as u32);
    small.set_height(h as u32);
    let sctx: CanvasRenderingContext2d =
        small.get_context("2d")?.ok_or("no 2d canvas")?.dyn_into()?;
    let img = crate::image_data(rgba, w as u32, h as u32)?;
    sctx.put_image_data(&img, 0.0, 0.0)?;
    ctx.draw_image_with_html_canvas_element_and_dw_and_dh(&small, 0.0, 0.0, dw as f64, dh as f64)?;
    // the labels, drawn small and stretched with smoothing (edges blend; the label values themselves are not changed)
    let lab = doc()
        .create_element("canvas")?
        .dyn_into::<HtmlCanvasElement>()?;
    lab.set_width(ow as u32);
    lab.set_height(oh as u32);
    let lctx: CanvasRenderingContext2d =
        lab.get_context("2d")?.ok_or("no 2d canvas")?.dyn_into()?;
    let mut px = vec![0u8; ow * oh * 4];
    for (i, l) in label.iter().enumerate() {
        px[i * 4..i * 4 + 3].copy_from_slice(&COLOURS[*l as usize]);
        px[i * 4 + 3] = 255;
    }
    let limg = crate::image_data(&px, ow as u32, oh as u32)?;
    lctx.put_image_data(&limg, 0.0, 0.0)?;
    ctx.set_global_alpha(0.55);
    ctx.set_image_smoothing_enabled(true);
    ctx.draw_image_with_html_canvas_element_and_dw_and_dh(&lab, 0.0, 0.0, dw as f64, dh as f64)?;
    ctx.set_global_alpha(1.0);
    Ok(())
}
