//! Perception page: the depth network (Depth Anything V2 small, metric outdoor) running in Rust with burn, on the CPU
//! or on WebGPU, chosen with a button. The page (`web/index.html`) only holds static markup; everything else,
//! including the download, the decompression, the network and the drawing, is Rust.

use birdseye_core::bars::Bars;
use burn::tensor::{Bytes, Device, Tensor, TensorData};
use std::cell::{Cell, RefCell};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement, HtmlInputElement};

#[cfg(feature = "gpu")]
mod gpu_train;
#[cfg(not(feature = "gpu"))]
#[path = "gpu_train_none.rs"]
mod gpu_train;
mod gravity;
mod keep;
mod learn;
mod map;
mod motion;
mod quiet;
mod render;
mod seg;
mod settings;
mod stats;

mod net196 {
    include!(concat!(env!("OUT_DIR"), "/model/metric_outdoor_196.rs"));
}
mod net266 {
    include!(concat!(env!("OUT_DIR"), "/model/metric_outdoor_266.rs"));
}
mod net196_in {
    include!(concat!(env!("OUT_DIR"), "/model/metric_indoor_196.rs"));
}
mod net266_in {
    include!(concat!(env!("OUT_DIR"), "/model/metric_indoor_266.rs"));
}

/// Depth networks: name, square input size, weights file. Index = 2 x (indoor) + (Standard size). The outdoor and indoor networks
/// have the same layers; they differ in weights and in the farthest distance they can say (80 m outdoor, 20 m indoor).
const DEPTH_TIERS: [(&str, usize, &str); 4] = [
    (
        "Outdoor Phone 196",
        196,
        "pkg-perception/depth_outdoor_196.bpk.gz",
    ),
    (
        "Outdoor Standard 266",
        266,
        "pkg-perception/depth_outdoor_266.bpk.gz",
    ),
    (
        "Indoor Phone 196",
        196,
        "pkg-perception/depth_indoor_196.bpk.gz",
    ),
    (
        "Indoor Standard 266",
        266,
        "pkg-perception/depth_indoor_266.bpk.gz",
    ),
];

enum DepthNet {
    Phone(net196::Model),
    Standard(net266::Model),
    PhoneIndoor(net196_in::Model),
    StandardIndoor(net266_in::Model),
}

impl DepthNet {
    fn forward(&self, x: Tensor<4>) -> Tensor<3> {
        match self {
            DepthNet::Phone(m) => m.forward(x),
            DepthNet::Standard(m) => m.forward(x),
            DepthNet::PhoneIndoor(m) => m.forward(x),
            DepthNet::StandardIndoor(m) => m.forward(x),
        }
    }
}
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

struct Loaded {
    device: Device,
    model: std::sync::Arc<DepthNet>,
    tier: usize,
    backend: &'static str,
}

thread_local! {
    static LOADED: RefCell<Option<Loaded>> = const { RefCell::new(None) };
    /// a load is running: a second caller waits for it instead of downloading the weights again
    static LOADING: Cell<bool> = const { Cell::new(false) };
    static BUSY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

// ---- small DOM helpers
fn win() -> web_sys::Window {
    web_sys::window().expect("no window")
}
fn doc() -> web_sys::Document {
    win().document().expect("no document")
}
/// True while the picture comes from a video file: the phone's own sensors say nothing about where that camera pointed.
pub(crate) fn source_is_file() -> bool {
    settings::is("source", "file")
}

fn now() -> f64 {
    win().performance().expect("no performance").now()
}
fn el<T: JsCast>(id: &str) -> T {
    doc()
        .get_element_by_id(id)
        .unwrap_or_else(|| panic!("missing #{id}"))
        .dyn_into::<T>()
        .unwrap_or_else(|_| panic!("#{id} has the wrong type"))
}
fn get(o: &JsValue, key: &str) -> JsValue {
    js_sys::Reflect::get(o, &JsValue::from_str(key)).unwrap_or(JsValue::UNDEFINED)
}
pub(crate) fn call(o: &JsValue, method: &str, args: &[JsValue]) -> Result<JsValue, JsValue> {
    let f: js_sys::Function = get(o, method)
        .dyn_into()
        .map_err(|_| JsValue::from_str(&format!("{method} is not available")))?;
    let a = js_sys::Array::new();
    for x in args {
        a.push(x);
    }
    f.apply(o, &a)
}
fn err_text(e: &JsValue) -> String {
    if let Some(s) = e.as_string() {
        return s;
    }
    let name = get(e, "name").as_string().unwrap_or_default();
    let msg = get(e, "message").as_string().unwrap_or_default();
    format!("{name} {msg}").trim().to_string()
}
fn out(text: &str) {
    el::<web_sys::HtmlElement>("pc-out").set_text_content(Some(text));
    if !LIVE.with(Cell::get) {
        status(text.lines().next().unwrap_or(""), false);
    }
}
/// WebGPU is in use: chosen in Settings, in a build that has it, on a browser that offers it.
pub(crate) fn webgpu() -> bool {
    cfg!(feature = "gpu")
        && settings::is("compute", "gpu")
        && !get(&win().navigator().into(), "gpu").is_undefined()
}

fn backend_name() -> &'static str {
    if webgpu() {
        "WebGPU"
    } else {
        "CPU"
    }
}

thread_local! {
    static BAR_OPEN: Cell<bool> = const { Cell::new(false) };
    static BAR_SWALLOW: Cell<bool> = const { Cell::new(false) };
    static BAR_TIMER: Cell<Option<i32>> = const { Cell::new(None) };
    static HAVE_FRAME: Cell<bool> = const { Cell::new(false) };
    static DEPTH_DRAWN: Cell<bool> = const { Cell::new(false) };
    /// Last GPS speed in m/s and the time it arrived (ms on the page clock).
    static SPEED: Cell<Option<(f64, f64)>> = const { Cell::new(None) };
    static GPS_ID: Cell<Option<f64>> = const { Cell::new(None) };
    static GPS_NOTE: RefCell<String> = const { RefCell::new(String::new()) };
}

// ---- the interface (static markup in web/index.html; behaviour here)

/// Whether the Render view is the one on screen.
pub(crate) fn render_view() -> bool {
    view() == 4
}

fn set_class(id: &str, class: &str, on: bool) {
    let _ = el::<web_sys::Element>(id)
        .class_list()
        .toggle_with_force(class, on);
}

/// The small pill at the bottom left.
fn status(text: &str, bad: bool) {
    el::<web_sys::HtmlElement>("fsd-status-t").set_text_content(Some(text));
    set_class("fsd-status", "bad", bad);
    // the settings window covers the status line: the same message shows inside it. An error stays for a while, so that the progress
    // messages of a network that loads in the background do not wipe it before it was read.
    if bad {
        hold_message();
    }
    if bad || now() >= HOLD_UNTIL.with(Cell::get) {
        el::<web_sys::HtmlElement>("set-msg").set_text_content(Some(text));
        set_class("set-msg", "d-none", text.is_empty());
        set_class("set-msg", "bad", bad);
    }
}

thread_local! {
    static HOLD_UNTIL: Cell<f64> = const { Cell::new(0.0) };
}

/// The message in the settings window is not replaced by a plain progress message for the next 10 seconds.
fn hold_message() {
    HOLD_UNTIL.with(|h| h.set(now() + 10_000.0));
}

fn each(selector: &str, mut f: impl FnMut(web_sys::Element)) {
    if let Ok(list) = doc().query_selector_all(selector) {
        for i in 0..list.length() {
            if let Some(Ok(e)) = list.item(i).map(|n| n.dyn_into::<web_sys::Element>()) {
                f(e);
            }
        }
    }
}

const VIEW_NAMES: &[&str] = settings::VIEWS;

/// The view on screen (setting `view`), numbered like `VIEW_NAMES`.
fn view() -> usize {
    VIEW_NAMES
        .iter()
        .position(|n| settings::is("view", n))
        .unwrap_or(0)
}

/// The view whose settings the Views pane shows (setting `setview`).
fn setview() -> usize {
    VIEW_NAMES
        .iter()
        .position(|n| settings::is("setview", n))
        .unwrap_or(0)
}

/// The Depth and Segmentation views are tools of development mode.
fn view_allowed(v: usize) -> bool {
    !matches!(VIEW_NAMES.get(v), Some(&"depth") | Some(&"seg")) || settings::on("dev")
}

/// Switches to the Views pane showing the settings of one view (0..5, numbered like `VIEW_NAMES`).
pub(crate) fn show_view_settings(v: usize) {
    settings::set("setview", VIEW_NAMES[v.min(5)]);
    sync_groups();
    show_pane("view");
}

/// The setting a button group sets: the colour buttons set the colour of the segment chosen above them.
fn setting_key(group: &str) -> String {
    if group == "gview" {
        format!("colour-{}", settings::get("colseg"))
    } else {
        group.to_string()
    }
}

/// The value a button group shows: always the setting it sets.
fn group_value(g: &str) -> String {
    settings::get(&setting_key(g))
}

/// Marks the active button of every button group.
fn sync_groups() {
    each("[data-group]", |e| {
        let g = e.get_attribute("data-group").unwrap_or_default();
        let v = e.get_attribute("data-value").unwrap_or_default();
        let _ = e
            .class_list()
            .toggle_with_force("active", group_value(&g) == v);
    });
    let sv = VIEW_NAMES[setview()];
    each(".vset", |e| {
        let _ = e
            .class_list()
            .toggle_with_force("on", e.get_attribute("data-view").as_deref() == Some(sv));
    });
    set_class("legend", "d-none", view() != 2);
    el::<web_sys::HtmlButtonElement>("centerbtn").set_disabled(view() != 3);
}

/// Switches the view (from the selector or the code), starts or stops the GPS as the map needs it.
fn set_view(v: usize) {
    status("", false); // a message of the last view does not follow to the next one
    settings::set("view", VIEW_NAMES[v]);
    sync_groups();
    show_view();
    update_gps();
    show_speed();
}

/// Tap on the selector: the next view in a fixed order.
fn cycle_view() {
    const ORDER: [usize; 6] = [0, 2, 1, 3, 4, 5];
    let order: Vec<usize> = ORDER.into_iter().filter(|v| view_allowed(*v)).collect();
    let cur = view();
    let i = order.iter().position(|v| *v == cur).unwrap_or(0);
    set_view(order[(i + 1) % order.len()]);
}

fn bar_set_open(open: bool) {
    BAR_OPEN.with(|b| b.set(open));
    set_class("viewbar", "open", open);
    set_class("viewcatch", "open", open);
}

fn bar_clear_timer() {
    if let Some(t) = BAR_TIMER.with(Cell::take) {
        win().clear_timeout_with_handle(t);
    }
}

/// Wires the view selector: tap = next view, hold = expand, then tap a view.
fn init_viewbar() {
    let bar: web_sys::HtmlElement = el("viewbar");
    let down = Closure::<dyn FnMut()>::new(|| {
        BAR_SWALLOW.with(|b| b.set(false));
        if BAR_OPEN.with(Cell::get) {
            return;
        }
        bar_clear_timer();
        let fire = Closure::once_into_js(|| {
            BAR_TIMER.with(|t| t.set(None));
            bar_set_open(true);
            // the click that ends this long press must not also switch the view
            BAR_SWALLOW.with(|b| b.set(true));
        });
        if let Ok(t) =
            win().set_timeout_with_callback_and_timeout_and_arguments_0(fire.unchecked_ref(), 380)
        {
            BAR_TIMER.with(|c| c.set(Some(t)));
        }
    });
    let _ = bar.add_event_listener_with_callback("pointerdown", down.as_ref().unchecked_ref());
    down.forget();
    for ev in ["pointerup", "pointercancel"] {
        let up = Closure::<dyn FnMut()>::new(bar_clear_timer);
        let _ = bar.add_event_listener_with_callback(ev, up.as_ref().unchecked_ref());
        up.forget();
    }
    let ctx = Closure::<dyn FnMut(web_sys::Event)>::new(|e: web_sys::Event| e.prevent_default());
    let _ = bar.add_event_listener_with_callback("contextmenu", ctx.as_ref().unchecked_ref());
    ctx.forget();
    each("#viewbar [data-group]", |e| {
        let v = e.get_attribute("data-value").unwrap_or_default();
        let c = Closure::<dyn FnMut(web_sys::Event)>::new(move |ev: web_sys::Event| {
            if !ev.is_trusted() {
                // a scripted click (the tests) picks the view directly
                choose("view", &v);
                return;
            }
            if BAR_SWALLOW.with(Cell::take) {
                return;
            }
            if BAR_OPEN.with(Cell::get) {
                bar_set_open(false);
                choose("view", &v);
            } else {
                cycle_view();
            }
        });
        if let Ok(h) = e.dyn_into::<web_sys::HtmlElement>() {
            h.set_onclick(Some(c.as_ref().unchecked_ref()));
        }
        c.forget();
    });
}

/// A button of a group was pressed.
fn choose(group: &str, value: &str) {
    HOLD_UNTIL.with(|h| h.set(0.0)); // a new action: its message replaces the old one
    let model_change = matches!(group, "compute" | "depthsize" | "segsize" | "scene");
    if model_change && BUSY.with(Cell::get) {
        status(
            "Stop the camera or wait for the run to end before changing the model",
            true,
        );
        return;
    }
    if reload_needed(group, value) && LIVE.with(Cell::get) {
        status(
            &format!("Stop the camera first: changing {group} reloads the page"),
            true,
        );
        return;
    }
    if group == "source" && LIVE.with(Cell::get) {
        status(
            "Turn the camera or the video off before changing the source",
            true,
        );
        return;
    }
    match group {
        "setview" | "view" => {
            let Some(v) = VIEW_NAMES.iter().position(|n| *n == value) else {
                status(&format!("There is no view {value}"), true);
                return;
            };
            if !view_allowed(v) {
                status("Depth and Segmentation need development mode", true);
                return;
            }
            if group == "view" {
                set_view(v);
                return;
            }
            settings::set("setview", VIEW_NAMES[v]);
        }
        _ => {
            let key = setting_key(group);
            if !settings::set(&key, value) || apply(&key) {
                return;
            }
        }
    }
    sync_groups();
    show_view();
    show_speed();
}

/// What has to happen after a setting changed, from a button or from a switch. True when the page reloads (nothing else is to be done then).
fn apply(key: &str) -> bool {
    match key {
        "compute" | "threads" if reload_needed(key, &settings::get(key)) => {
            reload_with_notice(key);
            return true;
        }
        "compute" => {
            // networks loaded for the other backend are dropped
            LOADED.with(|l| *l.borrow_mut() = None);
            seg::reset();
            preload();
        }
        "depthsize" | "scene" => {
            LOADED.with(|l| *l.borrow_mut() = None);
            preload();
        }
        "segsize" => preload(),
        "source" => learn::update_label(),
        "motion" => status(
            if settings::is("motion", "on") {
                "Motion on: it starts with the next Live (it needs the depth network)"
            } else {
                "Motion off"
            },
            false,
        ),
        "mapsize" => {
            render::reset();
            status(
                if settings::is("mapsize", "1") {
                    "Map size 100 m: the map starts again and keeps the street behind you three times as long"
                } else {
                    "Map size 40 m: the map starts again"
                },
                false,
            );
        }
        "camheight" => status(
            if settings::is("camheight", "0") {
                "Scale correction off: the map keeps the depth network's own scale"
            } else {
                "Camera height set: the next Live (or the next picture) uses it"
            },
            false,
        ),
        "speed" => update_gps(),
        "dev" => apply_dev(),
        "quiet-show" => quiet::apply_show(settings::on("quiet-show")),
        "trainsize" | "trainarch" | "train" | "train-cam" => learn::setting_changed(key),
        k if k.starts_with("colour-") => learn::setting_changed(k),
        k if UI_TOGGLES.iter().any(|(s, _)| *s == k) => apply_ui(k),
        _ => {}
    }
    false
}

/// Copies the text of a diagnostics box (or the statistics) to the clipboard, with the build id on top.
fn copy_text(id: &str, btn: &web_sys::Element) {
    let body = if id == "stats" {
        stats::text()
    } else {
        el::<web_sys::HtmlElement>(id)
            .text_content()
            .unwrap_or_default()
    };
    let text = format!(
        "FSD 17 build {} · {}\n{body}",
        option_env!("FSD_COMMIT").unwrap_or("unstamped"),
        backend_name()
    );
    let clip = get(&win().navigator().into(), "clipboard");
    let promise =
        call(&clip, "writeText", &[text.into()]).and_then(|p| p.dyn_into::<js_sys::Promise>());
    let Ok(promise) = promise else {
        status(
            "Copy is not available in this browser (it needs https)",
            true,
        );
        return;
    };
    let btn = btn.clone();
    wasm_bindgen_futures::spawn_local(async move {
        match JsFuture::from(promise).await {
            Ok(_) => {
                let old = btn.inner_html();
                btn.set_inner_html("<i class=\"bi bi-check2 me-1\"></i>Copied");
                sleep(1500).await;
                btn.set_inner_html(&old);
            }
            Err(e) => status(&format!("Copy failed: {}", err_text(&e)), true),
        }
    });
}

fn show_pane(name: &str) {
    each(".fsd-nav", |e| {
        let _ = e.class_list().toggle_with_force(
            "active",
            e.get_attribute("data-pane").as_deref() == Some(name),
        );
    });
    each(".pane", |e| {
        let _ = e
            .class_list()
            .toggle_with_force("active", e.id() == format!("pane-{name}"));
    });
    stats::refresh();
}

fn open_settings() {
    let gpu = !get(&win().navigator().into(), "gpu").is_undefined();
    let t = |id: &str, text: &str| el::<web_sys::HtmlElement>(id).set_text_content(Some(text));
    t(
        "about-build",
        option_env!("FSD_COMMIT").unwrap_or("unstamped"),
    );
    t("about-gpu", if gpu { "available" } else { "not available" });
    t("about-backend", backend_name());
    // the Views pane opens on the settings of the view that is on screen
    settings::set("setview", VIEW_NAMES[view()]);
    sync_groups();
    for id in ["backdrop", "settings"] {
        let _ = el::<web_sys::HtmlElement>(id)
            .style()
            .set_property("display", "block");
    }
    set_class("settings", "show", true);
    stats::refresh();
}

fn close_settings() {
    set_class("settings", "show", false);
    for id in ["backdrop", "settings"] {
        let _ = el::<web_sys::HtmlElement>(id)
            .style()
            .set_property("display", "none");
    }
}

fn set_live_button(on: bool) {
    set_class("pc-live", "on", on);
    set_class("speed", "live", on);
}

/// Draws the chosen view into the full-screen canvas, at the size of the camera picture.
fn show_view() {
    let v = view();
    map::show(v == 3);
    render::show(v == 4);
    quiet::show(v == 5);
    if v >= 3 || !HAVE_FRAME.with(Cell::get) {
        return;
    }
    let base: HtmlCanvasElement = el("pc-in");
    let (w, h) = (base.width(), base.height());
    let seg_ready = el::<HtmlCanvasElement>("pc-segview").width() > 16;
    let id = match view() {
        1 if seg_ready => "pc-segview",
        2 if DEPTH_DRAWN.with(Cell::get) => "pc-depth",
        _ => "pc-in",
    };
    let src: HtmlCanvasElement = el(id);
    if let Ok((_c, ctx)) = canvas("fsd-view", w, h) {
        let _ = ctx
            .draw_image_with_html_canvas_element_and_dw_and_dh(&src, 0.0, 0.0, w as f64, h as f64);
        set_class("stage", "has-frame", true);
    }
}

/// A run on a picked file ended: show its result full screen and close the settings.
fn after_file(view: usize, line: &str) {
    HAVE_FRAME.with(|f| f.set(true));
    settings::set("view", VIEW_NAMES[view]);
    sync_groups();
    show_view();
    close_settings();
    status(line, false);
}

// ---- full screen (hides the address bar and the other browser chrome)

fn fs_supported() -> bool {
    get(&doc().into(), "fullscreenEnabled")
        .as_bool()
        .unwrap_or(false)
}

fn fs_active() -> bool {
    let e = get(&doc().into(), "fullscreenElement");
    !(e.is_null() || e.is_undefined())
}

fn sync_fullscreen() {
    let on = fs_active();
    let btn: web_sys::HtmlElement = el("fs-btn");
    btn.set_inner_html(if on {
        "<i class=\"bi bi-fullscreen-exit\"></i>"
    } else {
        "<i class=\"bi bi-fullscreen\"></i>"
    });
    let label = if on {
        "Leave full screen"
    } else {
        "Full screen"
    };
    let _ = btn.set_attribute("aria-label", label);
    btn.set_title(label);
}

fn toggle_fullscreen() {
    if fs_active() {
        let _ = call(&doc().into(), "exitFullscreen", &[]);
        return;
    }
    let Some(root) = doc().document_element() else {
        return;
    };
    match call(&root.into(), "requestFullscreen", &[]) {
        Ok(p) => {
            if let Ok(p) = p.dyn_into::<js_sys::Promise>() {
                wasm_bindgen_futures::spawn_local(async move {
                    if let Err(e) = JsFuture::from(p).await {
                        status(&format!("Full screen was refused: {}", err_text(&e)), true);
                    }
                });
            }
        }
        Err(e) => status(
            &format!("Full screen is not available: {}", err_text(&e)),
            true,
        ),
    }
}

/// The toggle exists only where the browser offers full screen (Android Chrome does, iPhone Safari does not for pages).
fn init_fullscreen() {
    let supported = fs_supported();
    set_class("fs-btn", "d-none", !supported);
    if !supported {
        return;
    }
    let c = Closure::<dyn FnMut()>::new(toggle_fullscreen);
    el::<web_sys::HtmlElement>("fs-btn").set_onclick(Some(c.as_ref().unchecked_ref()));
    c.forget();
    let ch = Closure::<dyn FnMut()>::new(sync_fullscreen);
    let _ = doc().add_event_listener_with_callback("fullscreenchange", ch.as_ref().unchecked_ref());
    ch.forget();
    sync_fullscreen();
}

// ---- speed from the GPS

fn show_speed() {
    // only the number and the unit follow the speed switch; the camera button and the training label have their own
    set_class("speed-read", "d-none", !settings::on("speed"));
    let mph = settings::is("units", "mph");
    let num = match SPEED.with(Cell::get) {
        Some((ms, t)) if now() - t < 8000.0 => {
            format!("{:.0}", ms * if mph { 2.236_94 } else { 3.6 })
        }
        _ => "–".to_string(),
    };
    let t = |id: &str, text: &str| el::<web_sys::HtmlElement>(id).set_text_content(Some(text));
    t("spd-num", &num);
    t("spd-unit", if mph { "MPH" } else { "KM/H" });
    let note = GPS_NOTE.with(|n| n.borrow().clone());
    let live = LIVE.with(Cell::get);
    t(
        "spd-sub",
        &match (source_is_file(), live, note.is_empty()) {
            (false, false, _) => "Camera off".to_string(),
            (false, true, true) => "Live".to_string(),
            (false, true, false) => format!("Live · {note}"),
            (true, false, _) => "Video paused".to_string(),
            (true, true, _) => "Playing".to_string(),
        },
    );
}

/// The GPS runs while the camera is live (speed) or the map is shown, and not otherwise (battery).
fn update_gps() {
    let live_speed = LIVE.with(Cell::get) && !source_is_file() && settings::on("speed");
    if live_speed || view() == 3 {
        start_gps();
    } else {
        stop_gps();
    }
}

fn start_gps() {
    if GPS_ID.with(Cell::get).is_some() {
        return;
    }
    let geo = get(&win().navigator().into(), "geolocation");
    if geo.is_undefined() || geo.is_null() {
        GPS_NOTE.with(|n| *n.borrow_mut() = "no GPS here".into());
        return;
    }
    let ok = Closure::<dyn FnMut(JsValue)>::new(move |pos: JsValue| {
        let c = get(&pos, "coords");
        let speed = get(&c, "speed").as_f64().filter(|v| v.is_finite());
        let acc = get(&c, "accuracy").as_f64().unwrap_or(f64::NAN);
        stats::with(|s| {
            s.gps_fixes += 1;
            s.gps_acc = acc;
            if let Some(v) = speed {
                s.gps_with_speed += 1;
                s.top_speed = s.top_speed.max(v);
            }
        });
        SPEED.with(|s| s.set(speed.map(|v| (v, now()))));
        let lat = get(&c, "latitude").as_f64();
        let lon = get(&c, "longitude").as_f64();
        if let (Some(lat), Some(lon)) = (lat, lon) {
            let heading = get(&c, "heading").as_f64().filter(|v| v.is_finite());
            map::set_device(lat, lon, if acc.is_finite() { acc } else { 0.0 }, heading);
        }
        GPS_NOTE.with(|n| {
            *n.borrow_mut() = match speed {
                Some(_) => format!("GPS ±{acc:.0} m"),
                None => "GPS fix without speed".into(),
            }
        });
        show_speed();
    });
    let err = Closure::<dyn FnMut(JsValue)>::new(move |e: JsValue| {
        GPS_NOTE.with(|n| {
            *n.borrow_mut() = format!(
                "GPS: {}",
                get(&e, "message").as_string().unwrap_or_default()
            )
        });
        show_speed();
    });
    let opts = js_sys::Object::new();
    let _ = js_sys::Reflect::set(&opts, &"enableHighAccuracy".into(), &true.into());
    let _ = js_sys::Reflect::set(&opts, &"maximumAge".into(), &1000.into());
    let _ = js_sys::Reflect::set(&opts, &"timeout".into(), &30000.into());
    if let Ok(id) = call(
        &geo,
        "watchPosition",
        &[ok.as_ref().clone(), err.as_ref().clone(), opts.into()],
    ) {
        GPS_ID.with(|g| g.set(id.as_f64()));
        GPS_NOTE.with(|n| *n.borrow_mut() = "waiting for GPS".into());
    }
    ok.forget();
    err.forget();
}

fn stop_gps() {
    if let Some(id) = GPS_ID.with(Cell::take) {
        let geo = get(&win().navigator().into(), "geolocation");
        let _ = call(&geo, "clearWatch", &[id.into()]);
    }
    SPEED.with(|s| s.set(None));
    GPS_NOTE.with(|n| n.borrow_mut().clear());
}

thread_local! { static THREADS: Cell<usize> = const { Cell::new(1) }; }

/// Index into `DEPTH_TIERS` of the chosen scene and size.
fn depth_tier() -> usize {
    settings::index("depthsize")
        + if settings::is("scene", "indoor") {
            2
        } else {
            0
        }
}

/// Every element of the main screen has its own switch in Settings, Views (the menu button has none: it is the way back to the switches):
/// the setting that shows it and the element. A hidden element only gets the class `ui-off`, so its own logic (training label, legend,
/// centre button) goes on.
const UI_TOGGLES: [(&str, &str); 15] = [
    ("ui-live", "pc-live"),
    ("ui-train", "pc-train"),
    ("ui-status", "fsd-status"),
    ("ui-viewbar", "viewbar"),
    ("ui-fs", "fs-btn"),
    ("ui-build", "build"),
    ("ui-legend", "legend"),
    ("ui-centre", "centerbtn"),
    ("ui-menu", "menu-btn"),
    ("ui-unit", "spd-unit"),
    ("ui-hint", "hint"),
    ("ui-qclock", "q-time"),
    ("ui-qdate", "q-date"),
    ("ui-qplayer", "q-player"),
    ("ui-qtitle", "q-title"),
];

fn apply_ui(key: &str) {
    if let Some((_, target)) = UI_TOGGLES.iter().find(|(s, _)| *s == key) {
        // the menu button stays where it is and can be tapped when it is invisible: the settings must stay reachable
        let class = if key == "ui-menu" {
            "ui-ghost"
        } else {
            "ui-off"
        };
        set_class(target, class, !settings::on(key));
    }
}

/// Binds every switch of the page (`<input data-setting="key">`) to its setting: it shows the setting, and a change stores it and applies it.
fn bind_switches() {
    each("input[data-setting]", |e| {
        let Ok(input) = e.dyn_into::<HtmlInputElement>() else {
            return;
        };
        let key = input.get_attribute("data-setting").unwrap_or_default();
        input.set_checked(settings::on(&key));
        let c = Closure::<dyn FnMut()>::new({
            let (key, input) = (key.clone(), input.clone());
            move || {
                let _ = settings::set(&key, if input.checked() { "1" } else { "0" });
                apply(&key);
                show_speed();
            }
        });
        input.set_onchange(Some(c.as_ref().unchecked_ref()));
        c.forget();
    });
}

/// Shows or hides everything that belongs to development mode and keeps the switch in step.
fn apply_dev() {
    let on = settings::on("dev");
    set_class("dev-body", "d-none", !on);
    // Depth and Segmentation are views of development mode: their buttons, in the selector and in Views, are only there with it
    each("[data-group=view], [data-group=setview]", |e| {
        let name = e.get_attribute("data-value").unwrap_or_default();
        if name == "depth" || name == "seg" {
            let _ = e.class_list().toggle_with_force("d-none", !on);
        }
    });
    if !on {
        if !view_allowed(view()) {
            set_view(0);
        }
        if !view_allowed(setview()) {
            settings::set("setview", VIEW_NAMES[0]);
            sync_groups();
        }
    }
    learn::update_label();
    if !on {
        // the numbers of the last live picture belong to development mode too
        el::<web_sys::HtmlElement>("fsd-status-t").set_text_content(Some(""));
        // a video file chosen as the source cannot be changed back without the Development tab: back to the camera
        if source_is_file() && !LIVE.with(Cell::get) {
            choose("source", "cam");
            sync_groups();
        }
    }
    stats::refresh();
}

fn storage() -> Option<web_sys::Storage> {
    win().local_storage().ok().flatten()
}

fn is_isolated() -> bool {
    js_sys::Reflect::get(&js_sys::global(), &"crossOriginIsolated".into())
        .ok()
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

/// The page loads one of two builds, so a change of Compute or CPU threads reloads it. Says so first, and after the reload says what is
/// running now (the settings window opens again on the same pane).
fn reload_with_notice(key: &str) {
    let what = match key {
        "compute" if settings::is("compute", "gpu") => {
            "Compute: WebGPU. The page reloaded to load the build with WebGPU."
        }
        "compute" => "Compute: CPU. The page reloaded to load the multi-threaded CPU build.",
        _ => "CPU threads changed. The page reloaded to start the thread pool again.",
    };
    if let Some(s) = win().session_storage().ok().flatten() {
        if let Err(e) = s.set_item("fsd-notice", what) {
            status(
                &format!(
                    "Could not leave a note for after the reload: {}",
                    err_text(&e)
                ),
                true,
            );
        }
    }
    status("Switching the build: the page reloads in a moment…", false);
    wasm_bindgen_futures::spawn_local(async {
        sleep(900).await;
        if let Err(e) = win().location().reload() {
            status(
                &format!("The page could not reload: {}", err_text(&e)),
                true,
            );
        }
    });
}

/// After a reload that a setting asked for: says what happened and opens the settings window again.
fn show_notice() {
    let Some(s) = win().session_storage().ok().flatten() else {
        return;
    };
    if let Ok(Some(text)) = s.get_item("fsd-notice") {
        let _ = s.remove_item("fsd-notice");
        open_settings();
        show_pane("dev");
        status(&format!("{text} (build: {})", backend_name()), false);
        hold_message();
    }
}

thread_local! {
    static PRELOADING: Cell<bool> = const { Cell::new(false) };
    static PRELOAD_AGAIN: Cell<bool> = const { Cell::new(false) };
}

/// Loads the networks the settings name (the depth network of the chosen scene and size, the segmentation weights) in the background.
/// Called when the page starts and whenever such a setting changes; a view or the camera never starts a download.
fn preload() {
    if PRELOADING.with(|p| p.replace(true)) {
        PRELOAD_AGAIN.with(|a| a.set(true)); // a load is running: look at the settings again when it ends
        return;
    }
    wasm_bindgen_futures::spawn_local(async {
        loop {
            PRELOAD_AGAIN.with(|a| a.set(false));
            let r: Result<(), JsValue> = async {
                if LOADED.with(|l| l.borrow().is_none()) {
                    status("Loading the depth network…", false);
                    load().await?;
                }
                if !seg::loaded() {
                    status("Loading the segmentation network…", false);
                    seg::ready().await?;
                }
                Ok(())
            }
            .await;
            match r {
                Ok(()) => status("Networks loaded", false),
                Err(e) => {
                    let m = format!("Loading the networks failed: {}", err_text(&e));
                    out(&m);
                    status(&m, true);
                }
            }
            if !PRELOAD_AGAIN.with(Cell::get) {
                break;
            }
        }
        PRELOADING.with(|p| p.set(false));
    });
}

/// The networks a view needs must already be loaded (see `preload`): waits for a load that is running, says so when there is none.
async fn need_networks(depth: bool, seg_net: bool) -> Result<(), JsValue> {
    while PRELOADING.with(Cell::get) {
        sleep(100).await;
    }
    if depth && LOADED.with(|l| l.borrow().is_none()) {
        return Err("The depth network is not loaded. Change Depth scene or size in Settings to load it again.".into());
    }
    if seg_net && !seg::loaded() {
        return Err("The segmentation network is not loaded. Change Segmentation size in Settings to load it again.".into());
    }
    Ok(())
}

/// Whether choosing this value for a setting reloads the page. The page loads one of two builds (the one-line loader in index.html looks
/// at the setting `fsd-compute`): the multi-threaded CPU build, or the build with WebGPU (wgpu cannot be combined with shared-memory
/// threads); the thread pool is made once per load.
fn reload_needed(group: &str, value: &str) -> bool {
    match group {
        "compute" if value == "gpu" => !cfg!(feature = "gpu"),
        "compute" => cfg!(feature = "gpu") && is_isolated(),
        "threads" => threads() > 1 || cfg!(feature = "threads"),
        _ => false,
    }
}

/// A page that is not cross-origin isolated cannot use threads. The service worker (sw.js, written in Rust, crates/sw) adds the two
/// headers that GitHub Pages cannot send; registered once, the page reloads and the loader then picks the threaded build.
#[cfg(feature = "gpu")]
/// Returns true when the page is about to reload itself (first visit: the service worker has to take over for cross-origin isolation).
async fn start_isolation() -> bool {
    if is_isolated() {
        return false;
    }
    let nav: JsValue = win().navigator().into();
    let sw = get(&nav, "serviceWorker");
    if sw.is_undefined() || sw.is_null() {
        return false;
    }
    let session = win().session_storage().ok().flatten();
    let done = session
        .as_ref()
        .and_then(|s| s.get_item("fsd-coi-tried").ok().flatten())
        .is_some();
    if done {
        return false; // already reloaded once without effect: stay single threaded, no loop
    }
    let Ok(p) = call(&sw, "register", &["sw.js".into()]) else {
        return false;
    };
    if JsFuture::from(js_sys::Promise::from(p)).await.is_err() {
        return false;
    }
    let Ok(ready) = js_sys::Reflect::get(&sw, &"ready".into()) else {
        return false;
    };
    if JsFuture::from(js_sys::Promise::from(ready)).await.is_err() {
        return false;
    }
    if let Some(st) = session {
        let _ = st.set_item("fsd-coi-tried", "1");
    }
    win().location().reload().is_ok()
}

/// How many CPU threads the compute uses (1 when the page is not cross-origin isolated or the build has no threads).
pub(crate) fn threads() -> usize {
    THREADS.with(Cell::get)
}

#[cfg(feature = "threads")]
async fn start_threads() {
    if !is_isolated() {
        return;
    }
    let cores = get(&win().navigator().into(), "hardwareConcurrency")
        .as_f64()
        .unwrap_or(2.0) as usize;
    let n = if settings::is("threads", "half") {
        cores / 2
    } else {
        cores
    }
    .clamp(1, 8);
    if JsFuture::from(wasm_bindgen_rayon::init_thread_pool(n))
        .await
        .is_ok()
    {
        THREADS.with(|t| t.set(n));
        stats::refresh();
    }
}
#[cfg(not(feature = "threads"))]
async fn start_threads() {}

#[wasm_bindgen(start)]
pub fn main() {
    settings::init();
    // safety: a browser that never answers the service worker registration (blocked, private mode) must not keep the loading screen up
    wasm_bindgen_futures::spawn_local(async {
        sleep(6000).await;
        let _ = doc().body().map(|b| b.class_list().add_1("ready"));
    });
    wasm_bindgen_futures::spawn_local(async {
        #[cfg(feature = "gpu")]
        if start_isolation().await {
            return; // reloading: keep the page hidden so the screen does not flash twice
        }
        // the page is hidden by CSS until now (index.html), with a timer-free fallback if this never runs
        let _ = doc().body().map(|b| b.class_list().add_1("ready"));
        start_threads().await;
    });
    console_error_panic_hook::set_once();
    let on = |id: &str, f: Box<dyn FnMut()>| {
        let c = Closure::<dyn FnMut()>::new(f);
        el::<web_sys::HtmlElement>(id).set_onclick(Some(c.as_ref().unchecked_ref()));
        c.forget();
    };
    let build = option_env!("FSD_COMMIT").unwrap_or("unstamped");
    el::<web_sys::HtmlElement>("build").set_text_content(Some(&format!("build {build}")));
    on("menu-btn", Box::new(open_settings));
    on("centerbtn", Box::new(map::centre));
    on("viewcatch", Box::new(|| bar_set_open(false)));
    init_viewbar();
    map::init();
    render::init();
    quiet::init();
    learn::init();
    init_fullscreen();
    let pick = Closure::<dyn FnMut()>::new(|| {
        let is_video = el::<HtmlInputElement>("pc-file")
            .files()
            .and_then(|f| f.get(0))
            .is_some_and(|f| f.type_().starts_with("video"));
        if is_video && !LIVE.with(Cell::get) {
            let _ = settings::set("source", "file");
            sync_groups();
            show_speed();
        }
        // keep the file for the next visit
        if let Some(f) = el::<HtmlInputElement>("pc-file")
            .files()
            .and_then(|f| f.get(0))
        {
            wasm_bindgen_futures::spawn_local(async move {
                if let Err(e) = keep::save(&f).await {
                    status(
                        &format!("The file was not kept for the next visit: {}", err_text(&e)),
                        true,
                    );
                }
            });
        }
    });
    el::<HtmlInputElement>("pc-file").set_onchange(Some(pick.as_ref().unchecked_ref()));
    pick.forget();
    // the file picked in the last visit comes back
    wasm_bindgen_futures::spawn_local(async {
        match keep::load().await {
            Ok(Some(f)) => {
                let input = el::<HtmlInputElement>("pc-file");
                if input.files().is_none_or(|l| l.length() == 0) {
                    if let Err(e) = keep::fill(&input, &f) {
                        status(
                            &format!("The kept file could not be put back: {}", err_text(&e)),
                            true,
                        );
                    }
                }
            }
            Ok(None) => {}
            Err(e) => status(
                &format!("The kept file could not be read: {}", err_text(&e)),
                true,
            ),
        }
        show_notice();
        preload();
    });
    on("stats-reset", Box::new(stats::reset));
    each("[data-copy]", |e| {
        let id = e.get_attribute("data-copy").unwrap_or_default();
        let btn = e.clone();
        let c = Closure::<dyn FnMut()>::new(move || copy_text(&id, &btn));
        if let Ok(h) = e.dyn_into::<web_sys::HtmlElement>() {
            h.set_onclick(Some(c.as_ref().unchecked_ref()));
        }
        c.forget();
    });
    on("settings-close", Box::new(close_settings));
    on("backdrop", Box::new(close_settings));
    each("[data-group]", |e| {
        if e.get_attribute("data-group").as_deref() == Some("view") {
            return; // the view selector has its own tap and hold handling
        }
        let (g, v) = (
            e.get_attribute("data-group").unwrap_or_default(),
            e.get_attribute("data-value").unwrap_or_default(),
        );
        let c = Closure::<dyn FnMut()>::new(move || choose(&g, &v));
        if let Ok(h) = e.dyn_into::<web_sys::HtmlElement>() {
            h.set_onclick(Some(c.as_ref().unchecked_ref()));
        }
        c.forget();
    });
    each(".fsd-nav", |e| {
        let name = e.get_attribute("data-pane").unwrap_or_default();
        let c = Closure::<dyn FnMut()>::new(move || show_pane(&name));
        if let Ok(h) = e.dyn_into::<web_sys::HtmlElement>() {
            h.set_onclick(Some(c.as_ref().unchecked_ref()));
        }
        c.forget();
    });
    bind_switches();
    for (key, _) in UI_TOGGLES {
        apply_ui(key);
    }
    apply_dev();
    on("pc-run", Box::new(|| spawn(run())));
    on("pc-seg", Box::new(|| spawn(seg::run())));
    on("gpu-probe", Box::new(|| spawn(gpu_probe())));
    on(
        "pc-live",
        Box::new(|| {
            if LIVE.with(Cell::get) {
                LIVE.with(|l| l.set(false));
            } else {
                spawn(live());
            }
        }),
    );
    let gpu = !get(&win().navigator().into(), "gpu").is_undefined();
    if !gpu {
        let b = el::<web_sys::HtmlButtonElement>("btn-gpu");
        b.set_disabled(true);
        b.set_title("WebGPU is not available in this browser");
    }
    // the screen of the last visit
    set_view(view());
    el::<web_sys::HtmlElement>("pc-out").set_text_content(Some(&format!(
        "WebGPU in this browser: {}.",
        if gpu { "available" } else { "not available" }
    )));
}

fn spawn(f: impl std::future::Future<Output = Result<(), JsValue>> + 'static) {
    if BUSY.with(Cell::get) {
        status("Busy: wait for the current run, or stop the camera", true);
        return;
    }
    BUSY.with(|b| b.set(true));
    wasm_bindgen_futures::spawn_local(async move {
        if let Err(e) = f.await {
            let mut msg = format!("Failed: {}", err_text(&e));
            if msg.contains("poisoned")
                || msg.contains("DEVICE_HUNG")
                || msg.contains("device is lost")
            {
                // said as it is: no other backend is chosen behind the user's back
                msg.push_str(" — The graphics card stopped answering and was reset by the system. Reload the page; if WebGPU still fails, close all browser windows.");
            }
            el::<web_sys::HtmlElement>("pc-out").set_text_content(Some(&msg));
            status(&msg, true);
        }
        BUSY.with(|b| b.set(false));
    });
}

/// A text file that is always asked from the server (never from the browser's own cache).
async fn fetch_text_fresh(url: &str) -> Result<String, JsValue> {
    let init = js_sys::Object::new();
    js_sys::Reflect::set(&init, &"cache".into(), &"no-store".into())?;
    let p: js_sys::Promise =
        call(&win().into(), "fetch", &[url.into(), init.into()])?.dyn_into()?;
    let r: web_sys::Response = JsFuture::from(p).await?.dyn_into()?;
    if !r.ok() {
        return Err(format!("{url}: HTTP {}", r.status()).into());
    }
    JsFuture::from(r.text()?)
        .await?
        .as_string()
        .ok_or_else(|| JsValue::from_str(&format!("{url} is not text")))
}

/// A weights file of the build (`url` is `<dir>/<name>`). The download is kept in the browser's cache storage together with its
/// sha256 from `<dir>/weights.json`, and is used again for as long as the build still publishes that sha256: the 57 MB come over the
/// network once, not at every start and every new build.
pub(crate) async fn fetch_weights(url: &str) -> Result<Vec<u8>, JsValue> {
    let (dir, name) = url.rsplit_once('/').unwrap_or(("", url));
    let manifest = js_sys::JSON::parse(&fetch_text_fresh(&format!("{dir}/weights.json")).await?)?;
    let want = get(&manifest, name)
        .as_string()
        .ok_or_else(|| JsValue::from_str(&format!("{dir}/weights.json has no entry for {name}")))?;
    match keep::get_bytes("fsd-weights", name).await {
        Ok(Some((bytes, sha))) if sha == want => {
            out(&format!(
                "{name}: the copy kept in this browser is current ({:.0} MB).",
                bytes.len() as f64 / 1e6
            ));
            return Ok(bytes);
        }
        Ok(_) => {}
        Err(e) => status(
            &format!(
                "The kept copy of {name} could not be read: {}",
                err_text(&e)
            ),
            true,
        ),
    }
    let bytes = fetch_bytes(url).await?;
    if let Err(e) = keep::put_bytes("fsd-weights", name, &bytes, &want).await {
        status(
            &format!(
                "{name} could not be kept in this browser, it downloads again next time: {}",
                err_text(&e)
            ),
            true,
        );
    }
    Ok(bytes)
}

async fn fetch_bytes(url: &str) -> Result<Vec<u8>, JsValue> {
    let r: web_sys::Response = JsFuture::from(win().fetch_with_str(url))
        .await?
        .dyn_into()?;
    if !r.ok() {
        return Err(format!("{url}: HTTP {}", r.status()).into());
    }
    let b = JsFuture::from(r.array_buffer()?).await?;
    Ok(js_sys::Uint8Array::new(&b).to_vec())
}

/// ImageData from pixels. The pixels are copied into a fresh JavaScript array first: a view of the wasm memory is refused
/// by the browser once that memory is shared (the multi-threaded build).
pub(crate) fn image_data(px: &[u8], w: u32, h: u32) -> Result<web_sys::ImageData, JsValue> {
    let a = js_sys::Uint8ClampedArray::new_with_length(px.len() as u32);
    a.copy_from(px);
    web_sys::ImageData::new_with_js_u8_clamped_array_and_sh(&a, w, h)
}

/// Compute kernels that go to the graphics card in one submission (the library default is 32).
#[cfg(feature = "gpu")]
const GPU_TASKS_PER_SUBMIT: usize = 4;

thread_local! {
    /// The WebGPU device, started once per page: a second `init_async` for the same default device fails with
    /// "A server is still registered for device ..." (depth network, then segmentation, or a second depth load).
    static GPU_DEVICE: std::cell::RefCell<Option<Device>> = const { std::cell::RefCell::new(None) };
}

/// The library chooses each convolution and matrix product by running every candidate kernel on the user's card; in the browser it runs
/// all of them three times to warm up and ten times to measure, one after the other without waiting, so a card that is reset after about
/// two seconds of work is reset ("the device is poisoned"). One measured run per candidate keeps that burst to a third.
#[cfg(feature = "gpu")]
fn limit_autotune() {
    use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};
    let mut c = CubeClRuntimeConfig::default();
    c.autotune.bench.min_samples = 1;
    c.autotune.bench.max_samples = 1;
    // false only when the configuration was already set: it is set here, once, before the first device
    let _ = CubeClRuntimeConfig::try_set(c);
}

/// The compute device: the CPU backend, or WebGPU in a build that has it (the threaded CPU build has not: wgpu types are not Send with atomics).
pub(crate) async fn make_device(gpu: bool) -> Result<Device, JsValue> {
    if gpu {
        #[cfg(feature = "gpu")]
        {
            if let Some(d) = GPU_DEVICE.with(|g| g.borrow().clone()) {
                return Ok(d);
            }
            // few kernels per submission: Windows resets a graphics card that works on one submission for about 2 s ("device hung",
            // "the device is poisoned"), and a card that is never free also leaves the browser unresponsive
            limit_autotune();
            let d = Device::wgpu_options()
                .tasks_max(GPU_TASKS_PER_SUBMIT)
                .init_async()
                .await
                .map_err(|e| JsValue::from_str(&format!("WebGPU could not start: {e:?}")))?;
            GPU_DEVICE.with(|g| *g.borrow_mut() = Some(d.clone()));
            return Ok(d);
        }
        #[cfg(not(feature = "gpu"))]
        return Err(JsValue::from_str(
            "this build has no WebGPU (it is the multi-threaded CPU build)",
        ));
    }
    Ok(Device::flex())
}

/// What the browser says about the graphics adapter it hands to WebGPU (the same question the networks ask), as lines of text.
async fn adapter_report() -> Result<String, JsValue> {
    let gpu = get(&win().navigator().into(), "gpu");
    if gpu.is_undefined() || gpu.is_null() {
        return Err("This browser has no WebGPU.".into());
    }
    let opts = js_sys::Object::new();
    js_sys::Reflect::set(&opts, &"powerPreference".into(), &"high-performance".into())?;
    let p: js_sys::Promise = call(&gpu, "requestAdapter", &[opts.into()])?.dyn_into()?;
    let adapter = JsFuture::from(p).await?;
    if adapter.is_null() || adapter.is_undefined() {
        return Err("The browser gave no WebGPU adapter.".into());
    }
    let info = get(&adapter, "info");
    let field = |k: &str| get(&info, k).as_string().unwrap_or_default();
    let fallback = get(&adapter, "isFallbackAdapter")
        .as_bool()
        .unwrap_or(false);
    Ok(format!(
        "Adapter the browser gives WebGPU: vendor {:?}, architecture {:?}, device {:?}, description {:?}{}",
        field("vendor"),
        field("architecture"),
        field("device"),
        field("description"),
        if fallback { " (SOFTWARE fallback adapter)" } else { "" }
    ))
}

/// Button "Test WebGPU": which adapter, and how fast the card multiplies matrices, in steps that stay far below the 2 s after which
/// Windows resets a graphics card. Stops before a step that would take longer than about 1 s.
async fn gpu_probe() -> Result<(), JsValue> {
    let mut report = adapter_report().await?;
    out(&report);
    status("Testing WebGPU…", false);
    let device = make_device(true).await?;
    for n in [128usize, 256, 512, 1024, 2048] {
        // the first run of a size also compiles (and tunes) the kernels, the second one is the card's speed
        let mut times = [0.0f64; 2];
        let mut first_value = 0.0f32;
        for t in &mut times {
            let a = Tensor::<2>::from_data(TensorData::new(vec![0.5f32; n * n], [n, n]), &device);
            let t0 = now();
            let data = a
                .clone()
                .matmul(a)
                .into_data_async()
                .await
                .map_err(|e| JsValue::from_str(&format!("{e:?}")))?;
            *t = now() - t0;
            first_value = data.as_slice::<f32>().map(|v| v[0]).unwrap_or(0.0);
            if *t > 1500.0 {
                break;
            }
        }
        if times[1] == 0.0 {
            report.push_str(&format!(
                "\nmatrix {n}x{n}: first run {:.0} ms (too slow to repeat)",
                times[0]
            ));
        } else {
            report.push_str(&format!(
                "\nmatrix {n}x{n}: first run {:.0} ms, second run {:.0} ms = {:.1} GFLOP/s (value {first_value})",
                times[0],
                times[1],
                2.0 * (n as f64).powi(3) / (times[1] / 1000.0) / 1e9
            ));
        }
        out(&report);
        if times[1] > 120.0 || times[0] > 1500.0 {
            report.push_str("\nstopped here: the next size would take about 8x longer");
            break;
        }
    }
    out(&report);
    status(
        "WebGPU test finished (see Diagnostics: latest message)",
        false,
    );
    Ok(())
}

/// How long the live loop rests after a picture, as a multiple of the time the picture took (setting Power). Training takes the whole
/// computer: it is what the user asked it to do.
fn power_rest(from_file: bool) -> f64 {
    if learn::training_now(from_file) {
        return 0.0;
    }
    match settings::get("power").as_str() {
        "full" => 0.0,
        "saving" => 3.0,
        _ => 1.0,
    }
}

/// Loads the depth network once: a second caller (the camera loop and a file run, say) waits for the load that is running.
async fn load() -> Result<(), JsValue> {
    while LOADING.with(Cell::get) {
        sleep(100).await;
    }
    if LOADED.with(|l| l.borrow().is_some()) {
        return Ok(());
    }
    LOADING.with(|b| b.set(true));
    let r = load_now().await;
    LOADING.with(|b| b.set(false));
    // a setting changed while the weights came in: what arrived is not what is wanted now
    let stale = LOADED.with(|l| {
        l.borrow()
            .as_ref()
            .is_some_and(|x| x.tier != depth_tier() || x.backend != backend_name())
    });
    if r.is_ok() && stale {
        LOADED.with(|l| *l.borrow_mut() = None);
        return Err("A setting changed while the network was loading: it loads again".into());
    }
    r
}

async fn load_now() -> Result<(), JsValue> {
    let want_gpu = webgpu();
    let tier = depth_tier();
    let t0 = now();
    out(&format!("Starting the {} backend…", backend_name()));
    let device: Device = crate::make_device(want_gpu).await?;
    let t1 = now();
    out("Downloading the network (about 50 MB)…");
    let gz = fetch_weights(DEPTH_TIERS[tier].2).await?;
    let t2 = now();
    out(&format!("Unpacking {:.0} MB…", gz.len() as f64 / 1e6));
    let mut raw = Vec::with_capacity(gz.len() * 2);
    {
        use std::io::Read;
        flate2::read::GzDecoder::new(&gz[..])
            .read_to_end(&mut raw)
            .map_err(|e| JsValue::from_str(&format!("could not unpack the weights: {e}")))?;
    }
    drop(gz);
    let t3 = now();
    out(&format!(
        "Building the network from {:.0} MB of weights…",
        raw.len() as f64 / 1e6
    ));
    // let the page repaint before the long, blocking step
    sleep(30).await;
    let bytes = Bytes::from_bytes_vec(raw);
    let model = match tier {
        0 => DepthNet::Phone(net196::Model::from_bytes(bytes, &device)),
        1 => DepthNet::Standard(net266::Model::from_bytes(bytes, &device)),
        2 => DepthNet::PhoneIndoor(net196_in::Model::from_bytes(bytes, &device)),
        _ => DepthNet::StandardIndoor(net266_in::Model::from_bytes(bytes, &device)),
    };
    let t4 = now();
    LOADED.with(|l| {
        *l.borrow_mut() = Some(Loaded {
            device,
            model: std::sync::Arc::new(model),
            tier,
            backend: backend_name(),
        })
    });
    stats::with(|s| {
        s.depth_load = format!(
            "{:.0} ms ({:.0} download, {:.0} unpack, {:.0} build)",
            t4 - t0,
            t2 - t1,
            t3 - t2,
            t4 - t3
        )
    });
    out(&format!(
        "Network loaded on {}.\nbackend start {:.0} ms, download {:.0} ms, unpack {:.0} ms, build {:.0} ms\nNow pick an image or a video and press Run.",
        backend_name(),
        t1 - t0,
        t2 - t1,
        t3 - t2,
        t4 - t3
    ));
    Ok(())
}

async fn sleep(ms: i32) {
    let p = js_sys::Promise::new(&mut |res, _| {
        let _ = win().set_timeout_with_callback_and_timeout_and_arguments_0(&res, ms);
    });
    let _ = JsFuture::from(p).await;
}

async fn once(
    target: &web_sys::EventTarget,
    event: &str,
    timeout_ms: i32,
    then: impl FnOnce(),
) -> Result<(), JsValue> {
    let p = js_sys::Promise::new(&mut |res, _| {
        let c = Closure::once_into_js(move || {
            let _ = res.call0(&JsValue::NULL);
        });
        let opts = web_sys::AddEventListenerOptions::new();
        opts.set_once(true);
        let _ = target.add_event_listener_with_callback_and_add_event_listener_options(
            event,
            c.unchecked_ref(),
            &opts,
        );
    });
    then();
    let timeout = js_sys::Promise::new(&mut |res, _| {
        let _ = win().set_timeout_with_callback_and_timeout_and_arguments_0(&res, timeout_ms);
    });
    JsFuture::from(js_sys::Promise::race(&js_sys::Array::of2(&p, &timeout))).await?;
    Ok(())
}

fn canvas(
    id: &str,
    w: u32,
    h: u32,
) -> Result<(HtmlCanvasElement, CanvasRenderingContext2d), JsValue> {
    let c: HtmlCanvasElement = el(id);
    c.set_width(w);
    c.set_height(h);
    let ctx: CanvasRenderingContext2d = c.get_context("2d")?.ok_or("no 2d canvas")?.dyn_into()?;
    Ok((c, ctx))
}

/// The picture to analyse: an image file, or the middle frame of a video file, as RGBA at its own size.
/// Black bars that are part of the file (letterbox / pillarbox) are cut off: they are not part of the scene, and a
/// network that sees them reads the picture as nearer. Returns width, height, pixels and a note about the cut.
async fn load_picture(
    file: &web_sys::File,
    max_w: f64,
) -> Result<(usize, usize, Vec<u8>, String), JsValue> {
    let is_video = file.type_().starts_with("video");
    let url = web_sys::Url::create_object_url_with_blob(file)?;
    let mut bars: Option<Bars> = None;
    let (src, w, h): (JsValue, u32, u32) = if is_video {
        let v: web_sys::HtmlVideoElement = el("pc-video");
        v.set_muted(true);
        let target: web_sys::EventTarget = v.clone().into();
        once(&target, "loadeddata", 20000, || v.set_src(&url)).await?;
        let dur = v.duration();
        if !dur.is_finite() || v.video_width() == 0 {
            return Err(
                "the browser could not decode this video (H.264 works, H.265 usually does not)"
                    .into(),
            );
        }
        let (w, h) = (v.video_width(), v.video_height());
        // bars are looked for in five frames spread over the clip (a dark scene alone must not look like a bar)
        let (dw, dh) = shown_size(w, h, max_w);
        let (_c, ctx) = canvas("pc-in", dw, dh)?;
        let mut b = Bars::new(dw as usize, dh as usize);
        for f in [0.1, 0.3, 0.5, 0.7, 0.9] {
            once(&target, "seeked", 5000, || v.set_current_time(dur * f)).await?;
            draw(&ctx, v.as_ref(), dw, dh)?;
            b.add(&ctx.get_image_data(0.0, 0.0, dw as f64, dh as f64)?.data().0);
        }
        bars = Some(b);
        once(&target, "seeked", 5000, || v.set_current_time(dur / 2.0)).await?;
        (v.into(), w, h)
    } else {
        let img: web_sys::HtmlImageElement = doc().create_element("img")?.dyn_into()?;
        let target: web_sys::EventTarget = img.clone().into();
        once(&target, "load", 20000, || img.set_src(&url)).await?;
        let (w, h) = (img.natural_width(), img.natural_height());
        if w == 0 {
            return Err("the browser could not read this image".into());
        }
        (img.into(), w, h)
    };
    let (dw, dh) = shown_size(w, h, max_w);
    let (_c, ctx) = canvas("pc-in", dw, dh)?;
    draw(&ctx, &src, dw, dh)?;
    web_sys::Url::revoke_object_url(&url).ok();
    let bars = match bars {
        Some(b) => b,
        None => {
            let mut b = Bars::new(dw as usize, dh as usize);
            b.add(&ctx.get_image_data(0.0, 0.0, dw as f64, dh as f64)?.data().0);
            b
        }
    };
    let (l, t, pw, ph) = bars.picture();
    let img_data = ctx.get_image_data(l as f64, t as f64, pw as f64, ph as f64)?;
    let data = img_data.data().0;
    if (pw as u32, ph as u32) != (dw, dh) {
        // show what the network sees: the picture without the bars
        let (_c, shown) = canvas("pc-in", pw as u32, ph as u32)?;
        shown.put_image_data(&img_data, 0.0, 0.0)?;
    }
    let note = if (pw as u32, ph as u32) == (dw, dh) {
        format!("picture {pw}x{ph}, no black bars found")
    } else {
        format!(
            "picture {dw}x{dh} -> {pw}x{ph} (black bars cut: left {l}, right {}, top {t}, bottom {})",
            dw as usize - l - pw,
            dh as usize - t - ph
        )
    };
    Ok((pw, ph, data, note))
}

/// The picture is kept on screen at a sensible size.
fn shown_size(w: u32, h: u32, max_w: f64) -> (u32, u32) {
    let scale = (max_w / w as f64).min(1.0);
    (
        ((w as f64 * scale) as u32).max(1),
        ((h as f64 * scale) as u32).max(1),
    )
}

fn draw(ctx: &CanvasRenderingContext2d, src: &JsValue, dw: u32, dh: u32) -> Result<(), JsValue> {
    call(
        ctx.as_ref(),
        "drawImage",
        &[
            src.clone(),
            0.0.into(),
            0.0.into(),
            (dw as f64).into(),
            (dh as f64).into(),
        ],
    )?;
    Ok(())
}

/// RGBA at any size -> the network input: 196x196 (squashed, area-averaged), RGB, 0..1, ImageNet normalisation, planar.
fn preprocess(w: usize, h: usize, rgba: &[u8], size: usize) -> Vec<f32> {
    let mut out = birdseye_core::resize::rgba_to_planar_area(w, h, rgba, size, size);
    for c in 0..3 {
        for v in &mut out[c * size * size..(c + 1) * size * size] {
            *v = (*v - MEAN[c]) / STD[c];
        }
    }
    out
}

/// Side of the square input of the depth network that is loaded (or chosen, when none is loaded).
fn depth_size() -> usize {
    let tier = LOADED.with(|l| l.borrow().as_ref().map(|x| x.tier));
    DEPTH_TIERS[tier.unwrap_or_else(depth_tier)].1
}

/// A warm-to-cool colour ramp (near = warm), t in 0..1.
fn colour(t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    // piecewise linear through red, yellow, green, cyan, blue
    let stops: [[f32; 3]; 5] = [
        [220.0, 40.0, 30.0],
        [240.0, 200.0, 40.0],
        [60.0, 190.0, 80.0],
        [40.0, 190.0, 220.0],
        [50.0, 60.0, 190.0],
    ];
    let f = t * 4.0;
    let i = (f.floor() as usize).min(3);
    let w = f - i as f32;
    let mut o = [0u8; 3];
    for c in 0..3 {
        o[c] = (stops[i][c] * (1.0 - w) + stops[i + 1][c] * w) as u8;
    }
    o
}

/// One depth pass on a prepared input (196x196 planar). Returns metres per pixel and the time in ms.
async fn depth_infer(input: &[f32]) -> Result<(Vec<f32>, f64), JsValue> {
    let t0 = now();
    let size = depth_size();
    #[cfg(feature = "threads")]
    let depth = {
        // the forward pass runs on a pool thread: the page keeps drawing and tracking while the network works
        let (model, device) = LOADED.with(|l| {
            let b = l.borrow();
            let l = b.as_ref().ok_or("Press Load network first.")?;
            Ok::<_, JsValue>((l.model.clone(), l.device.clone()))
        })?;
        let input = input.to_vec();
        off_main(move || {
            let x = Tensor::<4>::from_data(TensorData::new(input, [1, 3, size, size]), &device);
            model
                .forward(x)
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| format!("{e:?}"))
        })
        .await
        .map_err(|e| JsValue::from_str(&e))?
    };
    #[cfg(not(feature = "threads"))]
    let depth = {
        let tensor = LOADED.with(|l| {
            let b = l.borrow();
            let l = b.as_ref().ok_or("Press Load network first.")?;
            let x = Tensor::<4>::from_data(
                TensorData::new(input.to_vec(), [1, 3, size, size]),
                &l.device,
            );
            Ok::<_, JsValue>(l.model.forward(x))
        })?;
        let data = tensor
            .into_data_async()
            .await
            .map_err(|e| JsValue::from_str(&format!("{e:?}")))?;
        data.try_to_vec::<f32>()
            .map_err(|e| JsValue::from_str(&format!("{e:?}")))?
    };
    let ms = now() - t0;
    stats::with(|s| s.depth.add(ms));
    Ok((depth, ms))
}

/// Runs `f` where it does not block the page: on a pool thread in the threaded build (the caller polls for the answer,
/// the main thread never waits on a lock), inline in the other builds.
#[cfg(feature = "threads")]
pub(crate) async fn off_main<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    let slot: Arc<(AtomicBool, Mutex<Option<T>>)> =
        Arc::new((AtomicBool::new(false), Mutex::new(None)));
    let s2 = slot.clone();
    rayon::spawn(move || {
        let v = f();
        *s2.1.lock().unwrap() = Some(v);
        s2.0.store(true, Ordering::Release);
    });
    while !slot.0.load(Ordering::Acquire) {
        sleep(3).await;
    }
    let v = slot.1.lock().unwrap().take();
    v.expect("the pool task stored its result")
}

/// For measurements (tools/dump_net_depth.mjs): the depth network's metres for one RGBA picture, `depth_size()` squared values.
/// The network must be loaded (Model -> Load the depth network now).
#[wasm_bindgen]
pub async fn depth_dump(rgba: Vec<u8>, w: u32, h: u32) -> Result<Vec<f32>, JsValue> {
    load().await?; // loads the network the first time
    let input = preprocess(w as usize, h as usize, &rgba, depth_size());
    Ok(depth_infer(&input).await?.0)
}

/// Draws the depth map and returns nearest, median, 98th percentile and farthest (metres).
fn draw_depth(depth: &[f32]) -> Result<(f32, f32, f32, f32), JsValue> {
    let size = depth_size();
    let mut s = depth.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let (lo, med, hi) = (s[0], s[s.len() / 2], s[s.len() - 1]);
    let p98 = s[(s.len() as f32 * 0.98) as usize];
    let (_c, ctx) = canvas("pc-depth", size as u32, size as u32)?;
    let mut px = vec![0u8; size * size * 4];
    let span = (p98 - lo).max(1e-3);
    for (i, d) in depth.iter().enumerate() {
        let c = colour((d - lo) / span);
        px[i * 4] = c[0];
        px[i * 4 + 1] = c[1];
        px[i * 4 + 2] = c[2];
        px[i * 4 + 3] = 255;
    }
    let img = crate::image_data(&px, size as u32, size as u32)?;
    ctx.put_image_data(&img, 0.0, 0.0)?;
    DEPTH_DRAWN.with(|d| d.set(true));
    Ok((lo, med, p98, hi))
}

async fn run() -> Result<(), JsValue> {
    let file = el::<HtmlInputElement>("pc-file")
        .files()
        .and_then(|f| f.get(0))
        .ok_or("Choose an image or a video first.")?;
    close_settings();
    need_networks(true, false).await?;
    out("Reading the picture…");
    let (w, h, rgba, cut_note) = load_picture(&file, 640.0).await?;
    let mut log = format!("{cut_note}\n");
    let input = preprocess(w, h, &rgba, depth_size());
    let mut depth: Vec<f32> = vec![];
    let backend = LOADED.with(|l| l.borrow().as_ref().map_or("", |x| x.backend));
    let mut last_ms = 0.0;
    for k in 0..4 {
        let (d, ms) = depth_infer(&input).await?;
        depth = d;
        last_ms = ms;
        log += &format!(
            "run {}{}: {:.0} ms\n",
            k + 1,
            if k == 0 { " (includes warm-up)" } else { "" },
            ms
        );
        out(&format!("Running on {backend}…\n{log}"));
        sleep(10).await;
    }
    let (lo, med, p98, hi) = draw_depth(&depth)?;
    let size = depth_size();
    out(&format!(
        "{backend}: picture {w}x{h} -> network {size}x{size}\n{log}depth in metres: nearest {lo:.2}, median {med:.2}, 98th percentile {p98:.2}, farthest {hi:.2}\n(warm = near, cool = far)\n{}",
        if depth.iter().any(|d| !d.is_finite()) { "WARNING: the output contains NaN or infinity\n" } else { "" }
    ));
    after_file(
        2,
        &format!(
            "depth {:.0} ms · nearest {lo:.1} m · median {med:.1} m",
            last_ms
        ),
    );
    Ok(())
}

// ---- live camera

thread_local! {
    static LIVE: Cell<bool> = const { Cell::new(false) };
}

/// Opens the back camera into the hidden video element.
async fn start_camera() -> Result<JsValue, JsValue> {
    let devices = get(&win().navigator().into(), "mediaDevices");
    if devices.is_undefined() || devices.is_null() {
        return Err("This browser has no camera access here (it needs https).".into());
    }
    let video = js_sys::Object::new();
    js_sys::Reflect::set(&video, &"facingMode".into(), &"environment".into())?;
    let ideal = |v: f64| {
        let o = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&o, &"ideal".into(), &v.into());
        o
    };
    js_sys::Reflect::set(&video, &"width".into(), &ideal(640.0))?;
    js_sys::Reflect::set(&video, &"height".into(), &ideal(480.0))?;
    let c = js_sys::Object::new();
    js_sys::Reflect::set(&c, &"video".into(), &video)?;
    js_sys::Reflect::set(&c, &"audio".into(), &false.into())?;
    let p: js_sys::Promise = call(&devices, "getUserMedia", &[c.into()])?.dyn_into()?;
    let stream = JsFuture::from(p).await?;
    let v: web_sys::HtmlVideoElement = el("pc-video");
    js_sys::Reflect::set(v.as_ref(), &"srcObject".into(), &stream)?;
    let pl: js_sys::Promise = call(v.as_ref(), "play", &[])?.dyn_into()?;
    JsFuture::from(pl).await?;
    for _ in 0..100 {
        if v.video_width() > 0 {
            return Ok(stream);
        }
        sleep(50).await;
    }
    Err("the camera gave no picture".into())
}

/// Opens the picked video file in the hidden video element (paused on its first picture); the live loop reads its frames like a camera's
/// and sets its speed with `pace_video`.
/// Black bars baked into a file are not cut here.
async fn start_video() -> Result<JsValue, JsValue> {
    let file = el::<HtmlInputElement>("pc-file")
        .files()
        .and_then(|f| f.get(0))
        .filter(|f| f.type_().starts_with("video"))
        .ok_or("Pick a video file in the menu under Input first.")?;
    let url = web_sys::Url::create_object_url_with_blob(&file)?;
    let v: web_sys::HtmlVideoElement = el("pc-video");
    v.set_loop(false);
    v.set_playback_rate(1.0);
    v.set_src(&url);
    let pl: js_sys::Promise = call(v.as_ref(), "play", &[])?.dyn_into()?;
    JsFuture::from(pl).await?;
    for _ in 0..100 {
        if v.video_width() > 0 {
            // wait on the first picture: the networks may take half a minute to load, and the clip must not run meanwhile
            let _ = call(v.as_ref(), "pause", &[]);
            return Ok(JsValue::from_str(&url));
        }
        sleep(50).await;
    }
    web_sys::Url::revoke_object_url(&url).ok();
    Err("the browser could not decode this video (H.264 works, H.265 usually does not)".into())
}

fn stop_source(token: &JsValue, from_file: bool) {
    if from_file {
        let v: web_sys::HtmlVideoElement = el("pc-video");
        let _ = call(v.as_ref(), "pause", &[]);
        v.remove_attribute("src").ok();
        v.set_loop(false);
        v.load();
        if let Some(url) = token.as_string() {
            web_sys::Url::revoke_object_url(&url).ok();
        }
    } else {
        stop_camera(token);
    }
}

fn stop_camera(stream: &JsValue) {
    if let Ok(tracks) = call(stream, "getTracks", &[]) {
        for t in js_sys::Array::from(&tracks).iter() {
            let _ = call(&t, "stop", &[]);
        }
    }
    let v: web_sys::HtmlVideoElement = el("pc-video");
    let _ = js_sys::Reflect::set(v.as_ref(), &"srcObject".into(), &JsValue::NULL);
}

/// The current camera frame as RGBA at a display size no wider than `max_w`; also drawn into the input canvas.
/// The pixels are only read back when a network needs them.
fn grab_camera(max_w: f64, need_pixels: bool) -> Result<(usize, usize, Vec<u8>), JsValue> {
    let v: web_sys::HtmlVideoElement = el("pc-video");
    let (dw, dh) = shown_size(v.video_width(), v.video_height(), max_w);
    let (_c, ctx) = canvas("pc-in", dw, dh)?;
    draw(&ctx, v.as_ref(), dw, dh)?;
    HAVE_FRAME.with(|f| f.set(true));
    let data = if need_pixels {
        ctx.get_image_data(0.0, 0.0, dw as f64, dh as f64)?.data().0
    } else {
        vec![]
    };
    Ok((dw as usize, dh as usize, data))
}

/// Motion: track every new camera picture (about camera rate) while Live runs; the networks run in their own loop.
async fn motion_loop() {
    let v: web_sys::HtmlVideoElement = el("pc-video");
    let mut last_draw = 0.0f64;
    while LIVE.with(Cell::get) {
        if !motion::wanted() {
            sleep(200).await;
            continue;
        }
        // the Render view follows the pose between the (slow) network results: arrow, heading and fading
        if render_view() && now() - last_draw > 200.0 {
            if let Some(pose) = motion::pose() {
                render::update_pose(pose, (now() / 1000.0) as f32);
                render::redraw();
                last_draw = now();
            }
        }
        match motion::step(&v) {
            Ok(true) => sleep(1).await,
            Ok(false) => sleep(5).await,
            Err(_) => sleep(100).await,
        }
    }
}

/// Clip seconds per picture the memory should get from a video file. About 0.5 s is half a metre of walking.
const CLIP_S_PER_PICTURE: f64 = 0.5;

/// Sets the speed of a video FILE so that the clip advances by about `CLIP_S_PER_PICTURE` while a network pass runs
/// (`pass_ms` = whole time of the last picture, `None` = nothing is computed: real time). A phone needs 5 s per picture:
/// at real time a 30 s clip would give 6 pictures and the tracker would work with depth that is seconds old in clip time.
fn pace_video(pass_ms: Option<f64>) {
    let v: web_sys::HtmlVideoElement = el("pc-video");
    let rate = match pass_ms {
        Some(ms) if ms > 0.0 => (CLIP_S_PER_PICTURE * 1000.0 / ms).clamp(0.0625, 1.0),
        _ => 1.0,
    };
    v.set_playback_rate(rate);
    if v.paused() && !v.ended() {
        let _ = call(v.as_ref(), "play", &[]);
    }
}

/// Camera loop: grab a frame, run what the view needs, draw it full screen, repeat until the button is pressed again.
async fn live() -> Result<(), JsValue> {
    close_settings();
    let from_file = source_is_file();
    status(
        if from_file {
            "Starting the video…"
        } else {
            "Starting the camera…"
        },
        false,
    );
    let stream = if from_file {
        start_video().await?
    } else {
        start_camera().await?
    };
    LIVE.with(|l| l.set(true));
    motion::reset();
    render::reset();
    learn::on_run_start();
    gravity::start();
    wasm_bindgen_futures::spawn_local(motion_loop());
    update_gps();
    stats::with(|s| s.live_since = Some(now()));
    set_live_button(true);
    show_speed();
    let backend = backend_name();
    let t_start = now();
    let mut frames = 0u32;
    let (mut ema_d, mut ema_s, mut ema_f) = (0.0f64, 0.0f64, 0.0f64);
    // frames per second come from the time BETWEEN frames, not from the work per frame (camera only does almost no work)
    let (mut ema_gap, mut prev_start) = (0.0f64, None::<f64>);
    let mut last_text = String::new();
    let mut result: Result<(), JsValue> = Ok(());
    let mut finished = false;
    while LIVE.with(Cell::get) {
        let t_frame = now();
        let mut idle = false;
        let step: Result<(), JsValue> = async {
            let both = settings::is("livenets", "both");
            let view = view();
            let render = view == 4; // the memory needs depth, classes and the pose
            let (use_depth, use_seg) = (
                both || view == 2 || render || (settings::is("motion", "on") && view < 3),
                both || view == 1 || render,
            );
            need_networks(use_depth, use_seg).await?;
            if view == 3 || view == 5 {
                // the map, the render grid and the quiet view need no picture: keep the camera or video running, do not compute
                stats::refresh();
                idle = true;
                sleep(250).await;
                return Ok(());
            }
            let (w, h, rgba) = grab_camera(640.0, use_depth || use_seg)?;
            // the pose when this picture was taken: the tracker keeps running while the networks compute
            let snap = motion::pose();
            let mut line = format!(
                "{backend} · {} {w}x{h}\n",
                if from_file { "video" } else { "camera" }
            );
            let mut compact: Vec<String> = vec![];
            let mut depth_keep: Option<Vec<f32>> = None;
            let mut label_keep: Option<(Vec<u8>, usize, usize)> = None;
            if use_depth {
                let input = preprocess(w, h, &rgba, depth_size());
                let (depth, ms) = depth_infer(&input).await?;
                motion::set_depth(&depth, depth_size());
                let (lo, med, _p98, _hi) = draw_depth(&depth)?;
                ema_d = if ema_d == 0.0 { ms } else { ema_d * 0.8 + ms * 0.2 };
                line += &format!("depth {ms:.0} ms (average {ema_d:.0}) · nearest {lo:.1} m, median {med:.1} m\n");
                compact.push(format!("depth {ms:.0} ms · nearest {lo:.1} m · median {med:.1} m"));
                if render {
                    depth_keep = Some(depth);
                }
            }
            if use_seg {
                let r = seg::infer(w, h, &rgba).await?;
                ema_s = if ema_s == 0.0 { r.ms } else { ema_s * 0.8 + r.ms * 0.2 };
                seg::draw_overlay(&r.label, r.ow, r.oh, w, h, &rgba)?;
                if render {
                    label_keep = Some((r.label.clone(), r.ow, r.oh));
                }
                let shares = seg::shares(&r.label);
                line += &format!("segmentation {:.0} ms (average {ema_s:.0}) · {shares}\n", r.ms);
                let top: Vec<&str> = shares.split(", ").take(3).collect();
                compact.push(format!("segmentation {:.0} ms · {}", r.ms, top.join(", ")));
            }
            let (depth_ok, label_ok) = (depth_keep.is_some(), label_keep.is_some());
            if render {
                if let (Some(pose), Some(depth), Some((label, lw, lh))) =
                    (snap, depth_keep, label_keep)
                {
                    // the picture's colours at the depth map's size, for the ground memory (far and near views)
                    let ds = depth_size();
                    let planar = birdseye_core::resize::rgba_to_planar_area(w, h, &rgba, ds, ds);
                    let mut rgb = vec![0u8; ds * ds * 3];
                    for k in 0..ds * ds {
                        for c in 0..3 {
                            rgb[k * 3 + c] = (planar[c * ds * ds + k] * 255.0) as u8;
                        }
                    }
                    render::integrate(
                        &depth,
                        depth_size(),
                        &label,
                        (lw, lh),
                        (w as f64, h as f64),
                        motion::hfov_deg(w as f64, h as f64),
                        pose,
                        motion::uses_gravity(),
                        (now() / 1000.0) as f32,
                        Some(&rgb),
                    );
                    // the ground trainer: a quarter of the time of a picture, never less than 80 ms
                    learn::tick(from_file, (ema_f * 0.25).clamp(80.0, 600.0));
                }
                compact.push(format!("{} pictures in the memory", render::integrations()));
                line += &format!(
                    "memory {} pictures · {} · {} · {} moving · drawing {:.0} ms ({} flat + {} standing cells) · pose {} · depth {} · classes {}\n",
                    render::integrations(),
                    render::scale_text(),
                    render::speed_text(
                        SPEED
                            .with(Cell::get)
                            .filter(|s| now() - s.1 < 8000.0)
                            .map(|s| s.0)
                    ),
                    render::movers_count(),
                    render::draw_stats().0,
                    render::draw_stats().1,
                    render::draw_stats().2,
                    if snap.is_some() { "yes" } else { "no" },
                    if depth_ok { "yes" } else { "no" },
                    if label_ok { "yes" } else { "no" }
                );
            }
            show_view();
            let ft = now() - t_frame;
            ema_f = if frames == 0 { ft } else { ema_f * 0.8 + ft * 0.2 };
            frames += 1;
            if let Some(p) = prev_start {
                let gap = t_frame - p;
                ema_gap = if ema_gap == 0.0 { gap } else { ema_gap * 0.8 + gap * 0.2 };
            }
            prev_start = Some(t_frame);
            let fps = if ema_gap > 0.0 { 1000.0 / ema_gap } else { 0.0 };
            idle = compact.is_empty();
            stats::with(|s| {
                s.frame.add(ft);
                s.camera = format!("{} {w}×{h}", if from_file { "video" } else { "camera" });
            });
            stats::refresh();
            if compact.is_empty() {
                compact.push("camera only".into());
            }
            last_text = format!(
                "{line}whole frame {ft:.0} ms (average {ema_f:.0}, {fps:.2} frames/s) · {frames} frames in {:.0} s",
                (now() - t_start) / 1000.0
            );
            el::<web_sys::HtmlElement>("pc-out").set_text_content(Some(&last_text));
            if settings::on("dev") {
                status(&format!("{} · {:.1} fps", compact.join(" · "), fps), false);
            } else {
                status("", false);
            }
            show_speed();
            Ok(())
        }
        .await;
        if let Err(e) = step {
            result = Err(e);
            break;
        }
        if from_file {
            let v: web_sys::HtmlVideoElement = el("pc-video");
            if v.ended() {
                finished = true;
                break;
            }
            pace_video(if idle {
                None
            } else {
                Some(ema_f * (1.0 + power_rest(from_file)))
            });
        }
        // camera only: no network ran, so do not spin the CPU; about 60 pictures a second is plenty.
        // With networks the loop rests for a share of the time a picture took (setting Power), so the computer is not at full load all the time.
        sleep(if idle {
            16
        } else {
            (ema_f * power_rest(from_file)) as i32
        })
        .await;
    }
    stop_source(&stream, from_file);
    LIVE.with(|l| l.set(false));
    update_gps();
    stats::with(|s| {
        if let Some(t) = s.live_since.take() {
            s.live_total_ms += now() - t;
        }
    });
    set_live_button(false);
    show_speed();
    if result.is_ok() && finished && learn::clip_requested() {
        learn::finish_clip().await;
    }
    if result.is_ok() {
        status("", false);
        out(&format!(
            "{}\n{last_text}",
            if finished {
                "The video has ended."
            } else {
                "Live stopped."
            }
        ));
    }
    result
}

/// Browser self-test of the GPU trainer (see `gpu_train::self_test`): the same toy problem on the card and on the CPU reference.
#[wasm_bindgen]
pub async fn gpu_selftest(
    steps: u32,
    tolerance: f32,
    width: u32,
    extra: u32,
) -> Result<String, JsValue> {
    gpu_train::self_test(steps as usize, tolerance, width as usize, extra as usize)
        .await
        .map_err(|e| JsValue::from_str(&e))
}
