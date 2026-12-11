//! Segmentation on the Perception page: SegFormer-B0 trained on Cityscapes (19 street classes), run in Rust with burn on
//! the CPU or WebGPU. Two size tiers (Phone, Standard), each with a landscape and a portrait network of the same weights.

use crate::*;
use std::collections::HashMap;

mod nets {
    pub mod l_phone {
        include!(concat!(env!("OUT_DIR"), "/model/seg_cs_192x384.rs"));
    }
    pub mod p_phone {
        include!(concat!(env!("OUT_DIR"), "/model/seg_cs_384x192.rs"));
    }
    pub mod l_std {
        include!(concat!(env!("OUT_DIR"), "/model/seg_cs_384x768.rs"));
    }
    pub mod p_std {
        include!(concat!(env!("OUT_DIR"), "/model/seg_cs_768x384.rs"));
    }
}

const WEIGHTS: &str = "pkg-perception/seg_cityscapes_b0.bpk.gz";

/// (name, landscape height, landscape width) of the size tiers. The portrait network is the same size turned around.
const TIERS: [(&str, usize, usize); 2] =
    [("Phone 192x384", 192, 384), ("Standard 384x768", 384, 768)];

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

enum Net {
    LPhone(nets::l_phone::Model),
    PPhone(nets::p_phone::Model),
    LStd(nets::l_std::Model),
    PStd(nets::p_std::Model),
}

impl Net {
    fn build(tier: usize, portrait: bool, raw: &[u8], device: &Device) -> Net {
        let b = || Bytes::from_bytes_vec(raw.to_vec());
        match (tier, portrait) {
            (0, false) => Net::LPhone(nets::l_phone::Model::from_bytes(b(), device)),
            (0, true) => Net::PPhone(nets::p_phone::Model::from_bytes(b(), device)),
            (_, false) => Net::LStd(nets::l_std::Model::from_bytes(b(), device)),
            (_, true) => Net::PStd(nets::p_std::Model::from_bytes(b(), device)),
        }
    }
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        match self {
            Net::LPhone(m) => m.forward(x),
            Net::PPhone(m) => m.forward(x),
            Net::LStd(m) => m.forward(x),
            Net::PStd(m) => m.forward(x),
        }
    }
}

struct SegState {
    gpu: bool,
    device: Device,
    raw: Vec<u8>,
    nets: HashMap<(usize, bool), std::sync::Arc<Net>>,
}

thread_local! {
    static SEG: RefCell<Option<SegState>> = const { RefCell::new(None) };
    /// 0 = Phone 192x384, 1 = Standard 384x768 (the default, remembered in `fsd-seg-tier`)
    static TIER: std::cell::Cell<usize> = const { std::cell::Cell::new(1) };
    static LOADING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Drops the loaded network (the backend changed).
pub fn reset() {
    SEG.with(|s| *s.borrow_mut() = None);
}

pub fn tier_name() -> &'static str {
    TIERS[TIER.with(Cell::get)].0
}

pub fn tier() -> usize {
    TIER.with(Cell::get)
}

pub fn set_tier(i: usize) {
    TIER.with(|t| t.set(i.min(TIERS.len() - 1)));
}

fn segout(text: &str) {
    el::<web_sys::HtmlElement>("pc-segout").set_text_content(Some(text));
    if !LIVE.with(Cell::get) {
        status(text.lines().next().unwrap_or(""), false);
    }
}

/// Loads the weights once: a second caller waits for the load that is running instead of downloading again.
async fn load_weights(want_gpu: bool) -> Result<(), JsValue> {
    while LOADING.with(Cell::get) {
        crate::sleep(100).await;
    }
    if SEG.with(|s| s.borrow().as_ref().is_some_and(|x| x.gpu == want_gpu)) {
        return Ok(());
    }
    LOADING.with(|b| b.set(true));
    let r = load_weights_now(want_gpu).await;
    LOADING.with(|b| b.set(false));
    r
}

async fn load_weights_now(want_gpu: bool) -> Result<(), JsValue> {
    let t0 = now();
    segout(&format!("Starting the {} backend…", backend_name()));
    let device: Device = crate::make_device(want_gpu).await?;
    segout("Downloading the segmentation network (about 14 MB)…");
    let gz = fetch_bytes(WEIGHTS).await?;
    let mut raw = Vec::with_capacity(gz.len() * 2);
    {
        use std::io::Read;
        flate2::read::GzDecoder::new(&gz[..])
            .read_to_end(&mut raw)
            .map_err(|e| JsValue::from_str(&format!("could not unpack the weights: {e}")))?;
    }
    segout(&format!(
        "Segmentation weights ready ({:.0} MB, {:.0} ms).",
        raw.len() as f64 / 1e6,
        now() - t0
    ));
    stats::with(|s| {
        s.seg_load = format!(
            "{:.0} ms ({:.0} MB unpacked)",
            now() - t0,
            raw.len() as f64 / 1e6
        )
    });
    SEG.with(|s| {
        *s.borrow_mut() = Some(SegState {
            gpu: want_gpu,
            device,
            raw,
            nets: HashMap::new(),
        })
    });
    Ok(())
}

/// Whether the weights for the chosen backend are already loaded.
pub fn loaded() -> bool {
    let gpu = crate::WEBGPU.with(std::cell::Cell::get);
    SEG.with(|s| s.borrow().as_ref().is_some_and(|x| x.gpu == gpu))
}

/// Makes sure the weights are loaded for the chosen backend.
pub async fn ready() -> Result<(), JsValue> {
    load_weights(crate::WEBGPU.with(std::cell::Cell::get)).await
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

/// Runs the chosen tier once on an RGBA picture. `ready()` must have been awaited.
pub async fn infer(w: usize, h: usize, rgba: &[u8]) -> Result<Seg, JsValue> {
    let tier = TIER.with(std::cell::Cell::get);
    let portrait = h > w;
    let (lh, lw) = (TIERS[tier].1, TIERS[tier].2);
    let (ih, iw) = if portrait { (lw, lh) } else { (lh, lw) };
    // build the network for this tier and orientation once
    let t_build = now();
    let built = SEG.with(|s| {
        let mut s = s.borrow_mut();
        let st = s.as_mut().ok_or("segmentation weights are not loaded")?;
        if let std::collections::hash_map::Entry::Vacant(e) = st.nets.entry((tier, portrait)) {
            e.insert(std::sync::Arc::new(Net::build(
                tier, portrait, &st.raw, &st.device,
            )));
            Ok::<bool, JsValue>(true)
        } else {
            Ok(false)
        }
    })?;
    let build_ms = if built { now() - t_build } else { 0.0 };
    let mut input_chw = birdseye_core::resize::rgba_to_planar_area(w, h, rgba, iw, ih);
    for c in 0..3 {
        for v in &mut input_chw[c * iw * ih..(c + 1) * iw * ih] {
            *v = (*v - MEAN[c]) / STD[c];
        }
    }
    let t0 = now();
    #[cfg(feature = "threads")]
    let logits = {
        let (net, device) = SEG.with(|s| {
            let s = s.borrow();
            let st = s.as_ref().expect("loaded");
            (st.nets[&(tier, portrait)].clone(), st.device.clone())
        });
        crate::off_main(move || {
            let x = Tensor::<4>::from_data(TensorData::new(input_chw, [1, 3, ih, iw]), &device);
            net.forward(x)
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| format!("{e:?}"))
        })
        .await
        .map_err(|e| JsValue::from_str(&e))?
    };
    #[cfg(not(feature = "threads"))]
    let logits = {
        let tensor = SEG.with(|s| {
            let s = s.borrow();
            let st = s.as_ref().expect("loaded");
            let x = Tensor::<4>::from_data(TensorData::new(input_chw, [1, 3, ih, iw]), &st.device);
            st.nets[&(tier, portrait)].forward(x)
        });
        let data = tensor
            .into_data_async()
            .await
            .map_err(|e| JsValue::from_str(&format!("{e:?}")))?;
        data.try_to_vec::<f32>()
            .map_err(|e| JsValue::from_str(&format!("{e:?}")))?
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
    let tier = TIER.with(std::cell::Cell::get);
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
    let img = crate::image_data(&*rgba, w as u32, h as u32)?;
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
