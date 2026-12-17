//! Perception page: the depth network (Depth Anything V2 small, metric outdoor) running in Rust with its own engine, on the CPU
//! or on WebGPU, chosen with a button. The page (`web/index.html`) only holds static markup; everything else,
//! including the download, the decompression, the network and the drawing, is Rust.

use birdseye_core::bars::Bars;
use std::cell::{Cell, RefCell};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement, HtmlInputElement};

mod clean;
mod cpu_worker;
#[cfg(feature = "gpu")]
mod gpu_mesh;
#[cfg(feature = "gpu")]
mod gpu_nn;
#[cfg(feature = "gpu")]
mod gpu_train;
#[cfg(not(feature = "gpu"))]
#[path = "gpu_train_none.rs"]
mod gpu_train;
mod gravity;
mod keep;
mod map;
mod mesh;
mod models;
mod motion;
mod net;
mod offer;
mod quiet;
mod remote;
mod render;
mod seg;
mod settings;
mod stats;

/// Depth networks: name, square input size, graph file. Index = 4 x (indoor) + size (0 = 196 px, 1 = 266 px, 2 = 518 px, 3 = 518 px Base).
/// The graph files (a few hundred KB each, made by `tools/make_depth_graphs.py`) are stored with the page; the weights are the published
/// checkpoint (`depth_anything_v2_metric_<scene>_<small|base>.safetensors`), which the page downloads from its original source (Hugging
/// Face) once and keeps in the browser, shared by the sizes of one scene.
/// The outdoor and indoor networks have the same layers; they differ in weights and in the farthest distance they can say (80 m outdoor,
/// 20 m indoor). The 518 px files are the same small network exported for a 518 px input (the size it was trained at): about 5x the
/// work of 266 px, much sharper depth (12 Dec 2026 comparison in CLAUDE.md).
/// Index = `DEPTH_PER_SCENE x indoor + size setting`. The Large network (1.3 GB of weights, CC-BY-NC) does not fit a browser tab: it runs on
/// the remote server only (`birdseye_core::fit` refuses it here before a byte is fetched).
const DEPTH_PER_SCENE: usize = 5;
const DEPTH_TIERS: [(&str, usize, &str); 10] = [
    ("Outdoor 196 px", 196, "depth_outdoor_small_196.onnx"),
    ("Outdoor 266 px", 266, "depth_outdoor_small_266.onnx"),
    ("Outdoor 518 px", 518, "depth_outdoor_small_518.onnx"),
    ("Outdoor 518 px Base", 518, "depth_outdoor_base_518.onnx"),
    ("Outdoor 518 px Large", 518, "depth_outdoor_large_518.onnx"),
    ("Indoor 196 px", 196, "depth_indoor_small_196.onnx"),
    ("Indoor 266 px", 266, "depth_indoor_small_266.onnx"),
    ("Indoor 518 px", 518, "depth_indoor_small_518.onnx"),
    ("Indoor 518 px Base", 518, "depth_indoor_base_518.onnx"),
    ("Indoor 518 px Large", 518, "depth_indoor_large_518.onnx"),
];

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

struct Loaded {
    net: std::sync::Arc<net::Net>,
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

#[wasm_bindgen]
extern "C" {
    /// The browser console only: storage trouble is never shown on the screen (Biff).
    #[wasm_bindgen(js_namespace = console, js_name = warn)]
    fn console_warn(text: &str);
}

pub(crate) fn now() -> f64 {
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
/// The graphics card is one of the places for the networks: Compute is WebGPU only, or Auto and the browser offers WebGPU. (Compute =
/// WebGPU only on a browser without it is not "no card": the card is asked for and its start fails with the error.)
pub(crate) fn webgpu() -> bool {
    cfg!(feature = "gpu")
        && match settings::get("compute").as_str() {
            "cpu" | "remote" => false,
            "gpu" => true,
            _ => !get(&win().navigator().into(), "gpu").is_undefined(),
        }
}

/// The graphics card for what runs on this device whatever the networks do (drawing the Render view, training the cleaning network):
/// the user's CPU only means no card; the remote server only moves the depth and segmentation networks away, not these.
pub(crate) fn local_card() -> bool {
    cfg!(feature = "gpu")
        && match settings::get("compute").as_str() {
            "cpu" => false,
            "gpu" => true,
            _ => !get(&win().navigator().into(), "gpu").is_undefined(),
        }
}

/// The CPU worker is one of the places for the networks: Compute is CPU only, or Auto. (Without cross-origin isolation it cannot start,
/// which is an error for CPU only and for Auto.)
pub(crate) fn cpu_place() -> bool {
    !(settings::is("compute", "gpu") || settings::is("compute", "remote"))
}

/// For the statistics: where each network's passes go and what each place measured.
pub(crate) fn placement_text() -> String {
    let depth = LOADED.with(|l| l.borrow().as_ref().map(|x| x.net.describe()));
    let seg = seg::placement();
    format!(
        "places: {}\ndepth: {}\nsegmentation: {}\nthe rest (tracker, memory, drawing, painting) runs on the page's own thread",
        match (webgpu(), cpu_place()) {
            _ if remote::wanted() => format!("remote server {}", remote::host()),
            (true, true) => format!("card and CPU worker ({} threads)", cpu_worker::threads()),
            (true, false) => "card only".to_string(),
            _ => format!("CPU worker only ({} threads)", cpu_worker::threads()),
        },
        depth.unwrap_or_else(|| "not loaded".into()),
        seg.unwrap_or_else(|| "not loaded".into())
    )
}

fn backend_name() -> &'static str {
    if remote::wanted() {
        return "remote server";
    }
    match (webgpu(), cpu_place()) {
        (true, true) => "WebGPU + CPU",
        (true, false) => "WebGPU",
        _ => "CPU",
    }
}

/// Starts what the setting Compute asks for and nothing else: the CPU worker (its thread pool) when the CPU is a place. A failure is the
/// error of the caller, never a reason to use the other place.
async fn ensure_engines() -> Result<(), JsValue> {
    if cpu_place() {
        cpu_worker::start().await?;
    }
    // the card for drawing the Render view also when the networks run on the remote server (it is not a place for the networks then)
    #[cfg(feature = "gpu")]
    if webgpu() {
        net::card().await?;
    } else if local_card() {
        // only drawing needs it: a card that will not start is said on screen and does not stop the remote networks
        if let Err(e) = net::card().await {
            status(&err_text(&e), true);
        }
    }
    Ok(())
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
    status_line(text, bad);
    mirror_in_settings(text, bad);
}

/// Only the pill on the screen (the live numbers of every picture: they mean nothing while the settings are open).
fn status_line(text: &str, bad: bool) {
    el::<web_sys::HtmlElement>("fsd-status-t").set_text_content(Some(text));
    set_class("fsd-status", "bad", bad);
}

fn mirror_in_settings(text: &str, bad: bool) {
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

/// Without development mode the selector offers Input, Render and Quiet only; Depth, Segmentation and Map are added by development mode.
fn dev_view(name: &str) -> bool {
    matches!(name, "depth" | "seg" | "map")
}

fn view_allowed(v: usize) -> bool {
    !VIEW_NAMES.get(v).is_some_and(|n| dev_view(n)) || settings::on("dev")
}

/// Switches to the Views pane showing the settings of one view (0..5, numbered like `VIEW_NAMES`).
pub(crate) fn show_view_settings(v: usize) {
    settings::set("setview", VIEW_NAMES[v.min(5)]);
    sync_groups();
    show_pane("view");
}

/// Marks the active button of every button group and greys out what cannot be chosen now.
fn sync_groups() {
    each("[data-group]", |e| {
        let g = e.get_attribute("data-group").unwrap_or_default();
        let v = e.get_attribute("data-value").unwrap_or_default();
        let _ = e
            .class_list()
            .toggle_with_force("active", settings::get(&g) == v);
    });
    let sv = VIEW_NAMES[setview()];
    each(".vset", |e| {
        let _ = e
            .class_list()
            .toggle_with_force("on", e.get_attribute("data-view").as_deref() == Some(sv));
    });
    apply_parts();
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
        status("Stop the camera first", true);
        return;
    }
    if reload_needed(group, value) && LIVE.with(Cell::get) {
        status(
            &format!("Stop the camera first: {group} reloads the page"),
            true,
        );
        return;
    }
    if group == "source" && LIVE.with(Cell::get) {
        status("Turn the camera off first", true);
        return;
    }
    match group {
        "setview" | "view" => {
            let Some(v) = VIEW_NAMES.iter().position(|n| *n == value) else {
                status(&format!("There is no view {value}"), true);
                return;
            };
            if !view_allowed(v) {
                status("Needs developer tools", true);
                return;
            }
            if group == "view" {
                set_view(v);
                return;
            }
            settings::set("setview", VIEW_NAMES[v]);
        }
        _ => {
            if !settings::set(group, value) || apply(group) {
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
        "threads" if reload_needed(key, &settings::get(key)) => {
            reload_with_notice(key);
            return true;
        }
        "compute" => {
            update_sbar();
            // networks made for the other places are dropped and made again (no reload: both places live in the page)
            LOADED.with(|l| *l.borrow_mut() = None);
            seg::reset();
            preload_after_change();
        }
        "depthsize" | "scene" => {
            LOADED.with(|l| *l.borrow_mut() = None);
            preload_after_change();
        }
        "segsize" => preload_after_change(),
        "remote-url" | "remote-token" | "remote-depth" => {
            // a different server: the networks are asked for again (only when Remote is chosen: otherwise the fields are just stored)
            if remote::wanted() {
                LOADED.with(|l| *l.borrow_mut() = None);
                seg::reset();
                preload_after_change();
            }
        }
        "motion" => status(
            if settings::is("motion", "on") {
                "Motion on"
            } else {
                "Motion off"
            },
            false,
        ),
        "camheight" => status(
            if settings::is("camheight", "0") {
                "Scale correction off"
            } else {
                "Camera height set"
            },
            false,
        ),
        "speed" => update_gps(),
        "dev" => apply_dev(),
        "quiet-show" => quiet::apply_show(settings::on("quiet-show")),
        "show-cars" | "show-people" => render::refresh_vehicles(),
        "cleanwhere" => {
            let was = clean::where_changed();
            let stopped = if was {
                " The running training was stopped: press Start training again."
            } else {
                ""
            };
            if settings::is("cleanwhere", "server") {
                status(&format!("Training runs on the server.{stopped}"), false);
            } else {
                status(&format!("Training runs on this device.{stopped}"), false);
            }
        }
        "cleanfill" => {
            if settings::on("cleanfill") {
                clean::ensure_model();
                status("Gap fill on (slower).", false);
            }
            render::redraw();
        }
        k if PARTS.iter().any(|p| p.key == k) => apply_ui(k),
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
        status("Copy not available here", true);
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
    // the network load the settings asked for while the window was open starts now, once, for the final choice
    if PRELOAD_WAITS.with(|w| w.replace(false)) {
        preload();
    }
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
                        status(&format!("Full screen refused: {}", err_text(&e)), true);
                    }
                });
            }
        }
        Err(e) => status(&format!("No full screen: {}", err_text(&e)), true),
    }
}

/// The toggle exists only where the browser offers full screen (Android Chrome does, iPhone Safari does not for pages).
fn init_fullscreen() {
    let supported = fs_supported();
    set_class("fs-btn", "d-none", !supported);
    update_sbar();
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
    update_sbar();
}

/// The small icons of the status bar (top right, next to full screen and the menu): each shows one state and says it in words as its
/// title. GPS (fix, waiting, off), source (camera / video file, lit while it runs), where the networks run (Compute setting), the
/// networks (loading, loaded, failed), training (lit while it trains). Called wherever one of these changes.
pub(crate) fn update_sbar() {
    let icon = |id: &str, glyph: &str, state: &str, title: &str| {
        let e = el::<web_sys::HtmlElement>(id);
        e.set_class_name(&format!("sb bi bi-{glyph} {state}"));
        e.set_title(title);
        let _ = e.set_attribute("aria-label", title);
    };
    let fresh = SPEED
        .with(Cell::get)
        .is_some_and(|(_, t)| now() - t < 8000.0);
    let note = GPS_NOTE.with(|n| n.borrow().clone());
    if GPS_ID.with(Cell::get).is_none() {
        icon(
            "sb-gps",
            "geo-alt",
            "off",
            "GPS is off (it runs while the camera is live with speed, or the map is shown)",
        );
    } else if fresh {
        icon("sb-gps", "geo-alt-fill", "ok", "GPS has a fix");
    } else {
        let t = if note.is_empty() {
            "GPS: waiting for a fix".to_string()
        } else {
            format!("GPS: {note}")
        };
        icon("sb-gps", "geo-alt", "warn", &t);
    }
    let file = source_is_file();
    let live = LIVE.with(Cell::get);
    let what = match (file, live) {
        (false, true) => "Camera: live",
        (false, false) => "Camera: off",
        (true, true) => "Video file: playing",
        (true, false) => "Video file: paused",
    };
    icon(
        "sb-src",
        if file { "film" } else { "camera-video" },
        if live { "ok" } else { "off" },
        what,
    );
    let (glyph, label) = match settings::get("compute").as_str() {
        "cpu" => ("cpu", "Work runs on: processor only"),
        "gpu" => ("gpu-card", "Work runs on: graphics card only"),
        "remote" => ("hdd-network", "Work runs on: remote server"),
        _ => (
            "lightning-charge-fill",
            "Compute: automatic (card and CPU, whichever is faster)",
        ),
    };
    match net::card_lost() {
        Some(why) => icon(
            "sb-comp",
            glyph,
            "bad",
            &format!("Card lost: {why}"),
        ),
        None => icon("sb-comp", glyph, "", label),
    }
    match NET_STATE.with(Cell::get) {
        1 => icon("sb-net", "cloud-download", "warn", "Networks: loading"),
        2 => match kept_copy() {
            Some(d) => icon(
                "sb-net",
                "check-circle-fill",
                "warn",
                &format!("Networks: offline copy ({d})"),
            ),
            None => icon("sb-net", "check-circle-fill", "ok", "Networks: loaded"),
        },
        3 => icon("sb-net", "exclamation-triangle-fill", "bad", "Networks: not loaded (see the status line)"),
        _ => icon("sb-net", "cloud-download", "off", "Networks: not loaded yet"),
    }
    let on = clean::running();
    let title = if on {
        "Training: the cleaning network"
    } else {
        "Training: off (Development)"
    };
    icon(
        "sb-train",
        "mortarboard",
        if on { "ok" } else { "off" },
        title,
    );
}

/// The browser took the graphics card away (the device-lost callback of the card): shown at once, never answered by a quiet switch to
/// another place by the user's setting; Auto leaves the card out of the places (see `Net::usable`) and says so.
pub(crate) async fn card_lost_notice() {
    update_sbar();
    if let Some(why) = net::card_lost() {
        status(
            &format!("Graphics card lost: {why}. Auto now uses the processor."),
            true,
        );
    }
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

/// The loaded depth network, when there is one.
pub(crate) fn loaded_net() -> Option<std::sync::Arc<net::Net>> {
    LOADED.with(|l| l.borrow().as_ref().map(|x| x.net.clone()))
}

/// Index into `DEPTH_TIERS` of the chosen scene and size.
fn depth_tier() -> usize {
    settings::index("depthsize")
        + if settings::is("scene", "indoor") {
            DEPTH_PER_SCENE
        } else {
            0
        }
}

// ---- the parts of the main screen: ONE table says which views need which part

/// The views as bits, in the order of `settings::VIEWS` (camera, seg, depth, map, render, quiet).
#[allow(dead_code)] // the whole vocabulary stays, a part for one of these views is one line in `PARTS`
const V_CAMERA: u8 = 1 << 0;
#[allow(dead_code)]
const V_SEG: u8 = 1 << 1;
const V_DEPTH: u8 = 1 << 2;
const V_MAP: u8 = 1 << 3;
#[allow(dead_code)]
const V_RENDER: u8 = 1 << 4;
const V_QUIET: u8 = 1 << 5;
const V_ALL: u8 = 0b11_1111;

/// One part of the main screen. `key` is the setting that switches it on and off (Settings, Views; empty when it has no switch: the map's
/// attribution is a licence requirement), `id` the element, `views` the views that need it. A part that the view does not need is not
/// shown at all (class `view-off`, written to the element as `data-views` too, so a test can read the table from the page); a part that
/// the user switched off gets `ui-off` (the menu button `ui-ghost`: it stays tappable, the settings must stay reachable). Both hide it,
/// each on its own account, and the part's own logic (training label, legend, centre button) goes on. A new part is ONE line here.
struct Part {
    key: &'static str,
    id: &'static str,
    views: u8,
}
const fn part(key: &'static str, id: &'static str, views: u8) -> Part {
    Part { key, id, views }
}
const PARTS: [Part; 16] = [
    part("ui-icons", "sb-icons", V_ALL),
    part("ui-live", "pc-live", V_ALL),
    part("ui-status", "fsd-status", V_ALL),
    part("ui-viewbar", "viewbar", V_ALL),
    part("ui-fs", "fs-btn", V_ALL),
    part("ui-build", "build", V_ALL),
    part("ui-legend", "legend", V_DEPTH),
    part("ui-centre", "centerbtn", V_MAP),
    part("", "map-attr", V_MAP),
    part("ui-menu", "menu-btn", V_ALL),
    part("ui-unit", "spd-unit", V_ALL),
    part("ui-hint", "hint", V_ALL),
    part("ui-qclock", "q-time", V_QUIET),
    part("ui-qdate", "q-date", V_QUIET),
    part("ui-qplayer", "q-player", V_QUIET),
    part("ui-qtitle", "q-title", V_QUIET),
];

/// Shows every part in the views that need it and in no other (called whenever the view changes).
fn apply_parts() {
    let v = view();
    for p in &PARTS {
        let needed = p.views & (1 << v) != 0;
        let e = el::<web_sys::HtmlElement>(p.id);
        let _ = e.class_list().toggle_with_force("view-off", !needed);
        if let Ok(b) = e.clone().dyn_into::<web_sys::HtmlButtonElement>() {
            b.set_disabled(!needed);
        }
        let names: Vec<&str> = (0..VIEW_NAMES.len())
            .filter(|i| p.views & (1 << i) != 0)
            .map(|i| VIEW_NAMES[i])
            .collect();
        let _ = e.set_attribute("data-views", &names.join(","));
    }
}

fn apply_ui(key: &str) {
    if let Some(p) = PARTS.iter().find(|p| p.key == key) {
        // the menu button stays where it is and can be tapped when it is invisible: the settings must stay reachable
        let class = if key == "ui-menu" {
            "ui-ghost"
        } else {
            "ui-off"
        };
        set_class(p.id, class, !settings::on(key));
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

/// Text fields bound to a setting by `data-text="<key>"` (the remote server's address and token): the field shows the stored value
/// and a change is stored and applied.
fn bind_texts() {
    each("input[data-text]", |e| {
        let Ok(input) = e.dyn_into::<HtmlInputElement>() else {
            return;
        };
        let key = input.get_attribute("data-text").unwrap_or_default();
        input.set_value(&settings::get(&key));
        let c = Closure::<dyn FnMut()>::new({
            let (key, input) = (key.clone(), input.clone());
            move || {
                let _ = settings::set(&key, input.value().trim());
                apply(&key);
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
        if dev_view(&name) {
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
    let what = if key == "threads" {
        "CPU threads: reloaded."
    } else {
        "The page reloaded."
    };
    if let Some(s) = win().session_storage().ok().flatten() {
        if let Err(e) = s.set_item("fsd-notice", what) {
            status(&format!("Note not saved: {}", err_text(&e)), true);
        }
    }
    status("Reloading…", false);
    wasm_bindgen_futures::spawn_local(async {
        sleep(900).await;
        if let Err(e) = win().location().reload() {
            status(&format!("Reload failed: {}", err_text(&e)), true);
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
    /// 0 nothing asked yet, 1 loading, 2 loaded, 3 failed or cancelled (shown by the status bar icon)
    static NET_STATE: Cell<u8> = const { Cell::new(0) };
    static PRELOADING: Cell<bool> = const { Cell::new(false) };
    static PRELOAD_AGAIN: Cell<bool> = const { Cell::new(false) };
}

thread_local! {
    /// a setting that needs other networks changed while the settings window was open: the load waits for the window to close
    static PRELOAD_WAITS: Cell<bool> = const { Cell::new(false) };
}

/// After a setting that needs other networks: loads them now, or, while the settings window is open, when it closes. So a scene and a size
/// chosen one after the other are ONE request for the final pair, not a download for the pair after the first button (Biff: the big indoor
/// network could not be reached, the first press asked for the outdoor one).
fn preload_after_change() {
    let open = el::<web_sys::HtmlElement>("settings")
        .class_list()
        .contains("show");
    if open {
        PRELOAD_WAITS.with(|w| w.set(true));
        mirror_in_settings("Loads when closed.", false);
    } else {
        preload();
    }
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
            NET_STATE.with(|n| n.set(1));
            update_sbar();
            let r: Result<(), JsValue> = async {
                // the places for the networks first: the CPU worker (its thread pool) and/or the card, as the setting Compute says
                while !ISOLATION_DONE.with(Cell::get) {
                    sleep(50).await;
                }
                status("Starting…", false);
                ensure_engines().await?;
                if LOADED.with(|l| l.borrow().is_none()) {
                    status("Loading depth…", false);
                    load().await?;
                }
                if !seg::loaded() {
                    status("Loading objects…", false);
                    seg::ready().await?;
                }
                // the segmentation network of the screen's orientation is built now, not at the first picture
                let w = win();
                let portrait = w
                    .inner_height()
                    .ok()
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0)
                    > w.inner_width().ok().and_then(|v| v.as_f64()).unwrap_or(0.0);
                seg::prepare(portrait).await?;
                Ok(())
            }
            .await;
            match r {
                Ok(()) => {
                    NET_STATE.with(|n| n.set(2));
                    CONN_LOST.with(|c| c.set(false));
                    status("Networks loaded", false);
                    offer::schedule();
                }
                Err(e) if models::cancelled(&e).is_some() => {
                    NET_STATE.with(|n| n.set(3));
                    cancelled_download(&models::cancelled(&e).unwrap_or_default());
                }
                Err(e) => {
                    NET_STATE.with(|n| n.set(3));
                    let m = format!("Loading the networks failed: {}", err_text(&e));
                    out(&m);
                    status(&m, true);
                }
            }
            update_sbar();
            if !PRELOAD_AGAIN.with(Cell::get) {
                break;
            }
        }
        PRELOADING.with(|p| p.set(false));
    });
}

/// The user closed the download dialog of `name`. A depth network that is not the default one goes back to the default (the user's
/// own request: "the setting returns to the default"), which then loads (and asks, if it is missing too); anything else stays as it is.
fn cancelled_download(name: &str) {
    let depth_keys = ["scene", "depthsize"];
    let off_default = depth_keys
        .iter()
        .any(|k| settings::get(k) != settings::default_of(k));
    if name.starts_with("depth_anything_") && off_default {
        // the size that was asked for is not offered again
        offer::decline(&format!("d{}", settings::index("depthsize")));
        for k in depth_keys {
            settings::set(k, settings::default_of(k));
        }
        sync_groups();
        status("Download cancelled. Default depth restored.", false);
        PRELOAD_AGAIN.with(|a| a.set(true));
    } else {
        status(&format!("{name}: download cancelled"), true);
    }
}

/// The networks a view needs must already be loaded (see `preload`): waits for a load that is running, says so when there is none.
async fn need_networks(depth: bool, seg_net: bool) -> Result<(), JsValue> {
    while PRELOADING.with(Cell::get) {
        sleep(100).await;
    }
    if depth && LOADED.with(|l| l.borrow().is_none()) {
        return Err("Depth network not loaded".into());
    }
    if seg_net && !seg::loaded() {
        return Err("Object network not loaded".into());
    }
    Ok(())
}

/// Whether choosing this value for a setting reloads the page. The page loads one of two builds (the one-line loader in index.html looks
/// at the setting `fsd-compute`): the multi-threaded CPU build, or the build with WebGPU (wgpu cannot be combined with shared-memory
/// threads); the thread pool is made once per load.
fn reload_needed(group: &str, _value: &str) -> bool {
    // the CPU worker's thread pool is made once per page
    group == "threads" && cpu_worker::remote().is_some()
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

thread_local! {
    /// The first-visit check for cross-origin isolation is over (the page is not about to reload): the CPU worker may start.
    static ISOLATION_DONE: Cell<bool> = const { Cell::new(false) };
}

#[wasm_bindgen(start)]
pub fn main() {
    // the CPU worker loads this same package; its own entry point is `cpu_worker_start`, and it has no page to mount
    if web_sys::window().is_none() {
        return;
    }
    settings::init();
    // safety: a browser that never answers the service worker registration (blocked, private mode) must not keep the loading screen up
    wasm_bindgen_futures::spawn_local(async {
        sleep(6000).await;
        let _ = doc().body().map(|b| b.class_list().add_1("ready"));
        // the service worker never answered (blocked, private mode): the isolation check is over; the CPU worker then reports that it
        // cannot start, which is an error to show
        ISOLATION_DONE.with(|d| d.set(true));
    });
    wasm_bindgen_futures::spawn_local(async {
        #[cfg(feature = "gpu")]
        if start_isolation().await {
            return; // reloading: keep the page hidden so the screen does not flash twice
        }
        // the page is hidden by CSS until now (index.html), with a timer-free fallback if this never runs
        let _ = doc().body().map(|b| b.class_list().add_1("ready"));
        ISOLATION_DONE.with(|d| d.set(true));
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
    clean::init();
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
                    // Biff: no storage or quota messages on the screen, anywhere. The file is still used in this visit.
                    console_warn(&format!("File not kept: {}", err_text(&e)));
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
                        status(&format!("Kept file not restored: {}", err_text(&e)), true);
                    }
                }
            }
            Ok(None) => {}
            Err(e) => status(&format!("Kept file unreadable: {}", err_text(&e)), true),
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
    models::wire();
    offer::wire();
    wire_online();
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
    bind_texts();
    for p in PARTS.iter().filter(|p| !p.key.is_empty()) {
        apply_ui(p.key);
    }
    apply_dev();
    on("pc-run", Box::new(|| spawn(run())));
    on("pc-seg", Box::new(|| spawn(seg::run())));
    on("gpu-probe", Box::new(|| spawn(gpu_probe())));
    on("remote-test", Box::new(remote::test_button));
    on(
        "remote-models",
        Box::new(|| wasm_bindgen_futures::spawn_local(remote::show_list())),
    );
    on("remote-send", Box::new(remote::send_button));
    remote::bind_send();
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
        status("Busy", true);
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
                msg.push_str(" — Card reset. Reload.");
            }
            el::<web_sys::HtmlElement>("pc-out").set_text_content(Some(&msg));
            status(&msg, true);
        }
        BUSY.with(|b| b.set(false));
    });
}

thread_local! {
    /// The last failed request never reached the server (no connection): `online` tries the load again.
    static CONN_LOST: Cell<bool> = const { Cell::new(false) };
    /// The app's files came from the copy this browser kept (the service worker could not reach the server): the date of that copy.
    /// While it is set the page says so (status line, the networks icon): the kept networks are used without a check against the server.
    static KEPT_COPY: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Set when the app runs from the copy kept in this browser: the date of that copy.
pub(crate) fn kept_copy() -> Option<String> {
    KEPT_COPY.with(|k| k.borrow().clone())
}

/// A request that failed before any answer came: says so (a refused or unreachable connection is not an HTTP error) and remembers it,
/// so that the page loads again when the browser reports the connection back (`wire_online`).
pub(crate) fn no_connection(url: &str, e: &JsValue) -> JsValue {
    CONN_LOST.with(|c| c.set(true));
    let host = url.split('/').nth(2).unwrap_or("the server");
    let file = url.rsplit('/').next().unwrap_or(url);
    JsValue::from_str(&format!(
        "No connection to {host}: {file} ({})",
        err_text(e)
    ))
}

/// When the browser says the connection is back: a network load that failed for want of it starts again, and map tiles that did not
/// arrive are asked for again. Nothing else is touched.
fn wire_online() {
    let cb = Closure::<dyn FnMut()>::new(|| {
        if NET_STATE.with(Cell::get) == 3 && CONN_LOST.with(|c| c.replace(false)) {
            status("Back online. Loading…", false);
            preload();
        } else if kept_copy().is_some() {
            status("Back online. Reload for the newest build.", false);
        }
        map::connection_back();
    });
    let _ = win().add_event_listener_with_callback("online", cb.as_ref().unchecked_ref());
    cb.forget();
    // the service worker reports what it cannot do on its own (a copy that could not be kept for a start without a connection)
    if let Ok(sw) = js_sys::Reflect::get(&win().navigator(), &"serviceWorker".into()) {
        if !sw.is_undefined() {
            let m = Closure::<dyn FnMut(web_sys::MessageEvent)>::new(|e: web_sys::MessageEvent| {
                if let Some(t) = e
                    .data()
                    .as_string()
                    .and_then(|t| t.strip_prefix("fsd-cache-failed: ").map(str::to_string))
                {
                    status(&t, true);
                }
            });
            let _ = call(
                &sw,
                "addEventListener",
                &["message".into(), m.as_ref().clone()],
            );
            m.forget();
        }
    }
}

/// A text file that is always asked from the server (never from the browser's own cache).
async fn fetch_text_fresh(url: &str) -> Result<String, JsValue> {
    let init = js_sys::Object::new();
    js_sys::Reflect::set(&init, &"cache".into(), &"no-store".into())?;
    let p: js_sys::Promise =
        call(&win().into(), "fetch", &[url.into(), init.into()])?.dyn_into()?;
    let r: web_sys::Response = JsFuture::from(p)
        .await
        .map_err(|e| no_connection(url, &e))?
        .dyn_into()?;
    if !r.ok() {
        return Err(format!("{url}: HTTP {}", r.status()).into());
    }
    // the service worker marks an answer from the copy it kept (no connection): said, never quiet
    let header = |k: &str| {
        call(&get(r.as_ref(), "headers"), "get", &[k.into()])
            .ok()
            .and_then(|v| v.as_string())
    };
    if header("x-fsd-served").as_deref() == Some("cache") {
        let date = header("date").unwrap_or_else(|| "an earlier visit".into());
        KEPT_COPY.with(|k| *k.borrow_mut() = Some(date.clone()));
        status(
            &format!("Offline ({date})"),
            false,
        );
        update_sbar();
    } else if KEPT_COPY.with(|k| k.borrow_mut().take()).is_some() {
        update_sbar();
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
    // an entry is the sha256 of a file stored next to the page, or {sha256, url} of a file that lives at its original source
    let entry = get(&manifest, name);
    // a file stored with the page is one of ours (the depth graphs are a few hundred KB): it comes without a question; a file at its original
    // source is third party and big: the user decides how it comes here (`models::ask`)
    let ours = entry.as_string().is_some();
    let (want, url) = match entry.as_string() {
        Some(sha) => (sha, url.to_string()),
        None => match (
            get(&entry, "sha256").as_string(),
            get(&entry, "url").as_string(),
        ) {
            (Some(sha), Some(u)) => (sha, u),
            _ => {
                return Err(JsValue::from_str(&format!(
                    "{dir}/weights.json has no entry for {name}"
                )))
            }
        },
    };
    let url = url.as_str();
    if !ours {
        // a big network file is never loaded into this browser: with Compute = Remote nothing is loaded here at all, and a file that
        // does not fit the tab is refused before a byte is read (it used to crash the tab)
        if remote::wanted() {
            return Err(JsValue::from_str(&format!(
                "{name} stays on the server (Compute: Remote)"
            )));
        }
        let size = match get(&entry, "bytes").as_f64() {
            Some(b) => Some(b),
            None => models::size_bytes(url).await,
        };
        if let Some(b) = size {
            let gb = get(&win().navigator(), "deviceMemory").as_f64();
            birdseye_core::fit::check_local(name, b, gb)
                .map_err(|e| JsValue::from_str(&format!("{e}. Use Compute: Remote")))?;
        }
    }
    match keep::get_bytes("fsd-weights", name).await {
        Ok(Some((bytes, sha))) if sha == want => {
            out(&if kept_copy().is_some() {
                format!(
                    "{name}: offline copy ({:.0} MB)",
                    bytes.len() as f64 / 1e6
                )
            } else {
                format!(
                    "{name}: ready ({:.0} MB)",
                    bytes.len() as f64 / 1e6
                )
            });
            return Ok(bytes);
        }
        Ok(_) => {}
        Err(e) => status(
            &format!("{name}: kept copy unreadable: {}", err_text(&e)),
            true,
        ),
    }
    // not in this browser (or an older build's copy): the user decides how it comes here
    let bytes = if ours {
        let b = fetch_bytes(url).await?;
        let got = models::sha256_hex(&b).await?;
        if got != want {
            return Err(JsValue::from_str(&format!(
                "{name} from this server has sha256 {got}, the manifest says {want}"
            )));
        }
        b
    } else {
        models::ask(name, url, &want).await?
    };
    if let Err(e) =
        keep::put_making_room("fsd-weights", name, &bytes, &want, &|t| console_warn(&t)).await
    {
        // Biff: no storage or quota messages on the screen, anywhere (the network is used in this visit, it is just not kept)
        console_warn(&format!(
            "{name} not kept in this browser: {}",
            err_text(&e)
        ));
    }
    Ok(bytes)
}

pub(crate) async fn fetch_bytes(url: &str) -> Result<Vec<u8>, JsValue> {
    let r: web_sys::Response = JsFuture::from(win().fetch_with_str(url))
        .await
        .map_err(|e| no_connection(url, &e))?
        .dyn_into()?;
    if !r.ok() {
        return Err(format!("{url}: HTTP {}", r.status()).into());
    }
    let b = JsFuture::from(r.array_buffer()?)
        .await
        .map_err(|e| no_connection(url, &e))?;
    Ok(js_sys::Uint8Array::new(&b).to_vec())
}

/// ImageData from pixels. The pixels are copied into a fresh JavaScript array first: a view of the wasm memory is refused
/// by the browser once that memory is shared (the multi-threaded build).
pub(crate) fn image_data(px: &[u8], w: u32, h: u32) -> Result<web_sys::ImageData, JsValue> {
    let a = js_sys::Uint8ClampedArray::new_with_length(px.len() as u32);
    a.copy_from(px);
    web_sys::ImageData::new_with_js_u8_clamped_array_and_sh(&a, w, h)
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
    #[cfg_attr(not(feature = "gpu"), allow(unused_mut))]
    let mut report = adapter_report().await?;
    out(&report);
    status("Testing WebGPU…", false);
    if !cfg!(feature = "gpu") {
        return Err(JsValue::from_str(
            "this build has no WebGPU (it is the multi-threaded CPU build)",
        ));
    }
    #[cfg(feature = "gpu")]
    gpu_matrix_probe(&mut report).await?;
    out(&report);
    status("WebGPU test done", false);
    Ok(())
}

/// The matrix products of the Test WebGPU button, with the page's own kernel (appends to `report`).
#[cfg(feature = "gpu")]
async fn gpu_matrix_probe(report: &mut String) -> Result<(), JsValue> {
    use fsd_nn::ops::Op;
    use fsd_nn::plan::{Plan, Src, Step};
    use fsd_nn::tensor::Tensor;
    let card = net::card().await?;
    for n in [128usize, 256, 512, 1024, 2048] {
        // one matrix product of the page's own kernel: the first run of a size also compiles it, the second one is the card's speed
        let plan = Plan {
            consts: vec![Tensor::float(vec![n, n], vec![0.5; n * n])],
            steps: vec![Step {
                op: Op::MatMul,
                inputs: vec![Src::Value(0), Src::Const(0)],
                out: 1,
                out_shape: vec![n, n],
            }],
            value_shapes: vec![vec![n, n], vec![n, n]],
            output: 1,
        };
        let runner =
            gpu_nn::GpuRunner::new(card.clone(), &plan).map_err(|e| JsValue::from_str(&e))?;
        let input = vec![0.5f32; n * n];
        let mut times = [0.0f64; 2];
        let mut first_value = 0.0f32;
        for t in &mut times {
            let t0 = now();
            let data = runner
                .run(&input)
                .await
                .map_err(|e| JsValue::from_str(&e))?;
            *t = now() - t0;
            first_value = data[0];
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
        out(report);
        if times[1] > 120.0 || times[0] > 1500.0 {
            report.push_str("\nstopped here: the next size would take about 8x longer");
            break;
        }
    }
    Ok(())
}

/// How long the live loop rests after a picture, as a multiple of the time the picture took (setting Power).
fn power_rest() -> f64 {
    // nothing heavy runs on this device when the networks are on the remote server: a rest would only slow the pictures down
    if remote::wanted() {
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
        return Err("Setting changed: loading again".into());
    }
    r
}

/// The name the remote server knows the chosen depth network by: `outdoor-small-518`, or the user's own `custom-<id>-<size>` when the
/// setting "remote-depth" holds one.
fn depth_remote_name(tier: usize) -> String {
    let own = settings::get("remote-depth");
    if !own.trim().is_empty() {
        return own.trim().to_string();
    }
    format!(
        "{}-{}-{}",
        if tier >= DEPTH_PER_SCENE {
            "indoor"
        } else {
            "outdoor"
        },
        ["small", "small", "small", "base", "large"][tier % DEPTH_PER_SCENE],
        DEPTH_TIERS[tier].1
    )
}

/// The input side of a depth network name: `custom-x-308` is 308, `outdoor-small-518` 518.
fn remote_depth_size(name: &str, fallback: usize) -> usize {
    name.rsplit('-')
        .next()
        .and_then(|n| n.parse().ok())
        .unwrap_or(fallback)
}

async fn load_now() -> Result<(), JsValue> {
    let (want_gpu, want_cpu) = (webgpu(), cpu_place());
    let tier = depth_tier();
    // the compute setting this load started under: a switch while the weights come in must make the result stale, not be stamped onto it
    let backend = backend_name();
    let t0 = now();
    if remote::wanted() {
        out("Contacting the server…");
        let line = remote::check().await?;
        let name = depth_remote_name(tier);
        let size = remote_depth_size(&name, DEPTH_TIERS[tier].1);
        // nothing is loaded into this browser: the server must have the network, and says so when it does not
        remote::ensure_net(&name).await?;
        let net = net::Net::remote(
            remote::Spec {
                kind: birdseye_core::fsdp::Kind::Depth,
                name,
                w: size,
                h: size,
            },
            vec![1, 3, size, size],
        );
        LOADED.with(|l| *l.borrow_mut() = Some(Loaded { net, tier, backend }));
        stats::with(|s| s.depth_load = format!("{:.0} ms (remote server)", now() - t0));
        out(&format!("Depth runs on the server: {line}"));
        return Ok(());
    }
    out(&format!("Getting the depth network for {}…", backend));
    let weights = net::fetch_model(DEPTH_TIERS[tier].2).await?;
    let t1 = now();
    let size = DEPTH_TIERS[tier].1;
    out(&format!(
        "Planning and building the network on {}…",
        backend
    ));
    sleep(30).await;
    let net = net::Net::new(&weights, vec![1, 3, size, size], want_gpu, want_cpu).await?;
    let t2 = now();
    LOADED.with(|l| *l.borrow_mut() = Some(Loaded { net, tier, backend }));
    stats::with(|s| {
        s.depth_load = format!(
            "{:.0} ms ({:.0} download and read, {:.0} plan and build on each place)",
            t2 - t0,
            t1 - t0,
            t2 - t1
        )
    });
    out(&format!(
        "Loaded on {}: read {:.0} ms, build {:.0} ms",
        backend,
        t1 - t0,
        t2 - t1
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
            return Err("Cannot decode this video (use H.264)".into());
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
    let net = LOADED.with(|l| {
        l.borrow()
            .as_ref()
            .map(|l| l.net.clone())
            .ok_or("Press Load network first.")
    })?;
    let depth = net.run(input.to_vec()).await?;
    let ms = now() - t0;
    stats::with(|s| s.depth.add(ms));
    Ok((depth, ms))
}

/// For measurements (tools/dump_net_depth.mjs): the depth network's metres for one RGBA picture, `depth_size()` squared values.
/// The network must be loaded (Model -> Load the depth network now).
#[wasm_bindgen]
pub async fn depth_dump(rgba: Vec<u8>, w: u32, h: u32) -> Result<Vec<f32>, JsValue> {
    ensure_engines().await?;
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
        out(&format!("Running {backend}…\n{log}"));
        sleep(10).await;
    }
    let (lo, med, p98, hi) = draw_depth(&depth)?;
    let size = depth_size();
    // ui-text-ok: development diagnostics (numbers)
    out(&format!(
        "{backend} {w}x{h} to {size}\n{log}depth in metres: nearest {lo:.2}, median {med:.2}, p98 {p98:.2}, farthest {hi:.2}\n{}",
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
    /// Picture area of the video element as fractions (left, top, width, height): a video FILE with black bars baked in is cut
    /// to its picture; a camera is always the whole frame.
    static CROP: Cell<(f64, f64, f64, f64)> = const { Cell::new((0.0, 0.0, 1.0, 1.0)) };
}

/// The picture area of the video element in its own pixels: (left, top, width, height).
pub(crate) fn source_rect(v: &web_sys::HtmlVideoElement) -> (f64, f64, f64, f64) {
    let (fx, fy, fw, fh) = CROP.with(Cell::get);
    let (w, h) = (v.video_width() as f64, v.video_height() as f64);
    (
        (fx * w).round(),
        (fy * h).round(),
        (fw * w).round().max(1.0),
        (fh * h).round().max(1.0),
    )
}

/// Draws the picture area of the video element scaled to `dw` x `dh`.
pub(crate) fn draw_video(
    ctx: &CanvasRenderingContext2d,
    v: &web_sys::HtmlVideoElement,
    dw: u32,
    dh: u32,
) -> Result<(), JsValue> {
    let (sx, sy, sw, sh) = source_rect(v);
    call(
        ctx.as_ref(),
        "drawImage",
        &[
            v.clone().into(),
            sx.into(),
            sy.into(),
            sw.into(),
            sh.into(),
            0.0.into(),
            0.0.into(),
            (dw as f64).into(),
            (dh as f64).into(),
        ],
    )?;
    Ok(())
}

/// Looks for black bars baked into the picked video file in five pictures spread over the clip (a dark scene alone is not a bar:
/// at most a third of an axis is ever cut) and remembers the picture area in `CROP`. Leaves the clip at its start.
async fn find_video_bars(v: &web_sys::HtmlVideoElement) -> Result<String, JsValue> {
    let dur = v.duration();
    let (w, h) = (v.video_width(), v.video_height());
    if !dur.is_finite() || w == 0 || h == 0 {
        return Err("Video has no size".into());
    }
    let target: web_sys::EventTarget = v.clone().into();
    let (dw, dh) = shown_size(w, h, 320.0);
    let (_c, ctx) = canvas("pc-in", dw, dh)?;
    let mut b = Bars::new(dw as usize, dh as usize);
    for f in [0.1, 0.3, 0.5, 0.7, 0.9] {
        once(&target, "seeked", 5000, || v.set_current_time(dur * f)).await?;
        draw(&ctx, v.as_ref(), dw, dh)?;
        b.add(&ctx.get_image_data(0.0, 0.0, dw as f64, dh as f64)?.data().0);
    }
    once(&target, "seeked", 5000, || v.set_current_time(0.0)).await?;
    let (l, t, pw, ph) = b.picture();
    CROP.with(|c| {
        c.set((
            l as f64 / dw as f64,
            t as f64 / dh as f64,
            pw as f64 / dw as f64,
            ph as f64 / dh as f64,
        ))
    });
    Ok(if (pw as u32, ph as u32) == (dw, dh) {
        format!("video {w}x{h}, no black bars found")
    } else {
        let (_, _, cw, ch) = source_rect(v);
        format!(
            "video {w}x{h} -> picture {cw}x{ch} (black bars cut: left {:.0} px, right {:.0}, top {:.0}, bottom {:.0})",
            l as f64 / dw as f64 * w as f64,
            (dw as usize - l - pw) as f64 / dw as f64 * w as f64,
            t as f64 / dh as f64 * h as f64,
            (dh as usize - t - ph) as f64 / dh as f64 * h as f64
        )
    })
}

/// Opens the back camera into the hidden video element.
async fn start_camera() -> Result<JsValue, JsValue> {
    let devices = get(&win().navigator().into(), "mediaDevices");
    if devices.is_undefined() || devices.is_null() {
        return Err("No camera access (needs https).".into());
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
    CROP.with(|c| c.set((0.0, 0.0, 1.0, 1.0)));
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
/// Black bars baked into a file are found and cut (`find_video_bars`).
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
            let note = find_video_bars(&v).await?;
            status(&note, false);
            return Ok(JsValue::from_str(&url));
        }
        sleep(50).await;
    }
    web_sys::Url::revoke_object_url(&url).ok();
    Err("Cannot decode this video (use H.264)".into())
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
    let (_, _, sw, sh) = source_rect(&v);
    let (dw, dh) = shown_size(sw as u32, sh as u32, max_w);
    let (_c, ctx) = canvas("pc-in", dw, dh)?;
    draw_video(&ctx, &v, dw, dh)?;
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
            let view = view();
            let render = view == 4; // the memory needs depth, classes and the pose
            let (use_depth, use_seg) = (
                view == 2 || render || (settings::is("motion", "on") && view < 3),
                view == 1 || render,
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
            // both networks at once: each pass goes to the place the scheduler picks (net.rs), so with a card and the CPU worker the two
            // can run side by side
            let depth_pass = async {
                if use_depth {
                    let input = preprocess(w, h, &rgba, depth_size());
                    Some(depth_infer(&input).await)
                } else {
                    None
                }
            };
            let seg_pass = async {
                if use_seg {
                    Some(seg::infer(w, h, &rgba).await)
                } else {
                    None
                }
            };
            let (depth_res, seg_res) = net::join(depth_pass, seg_pass).await;
            if use_depth {
                let (depth, ms) = depth_res.expect("the depth pass was made")?;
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
                let r = seg_res.expect("the segmentation pass was made")?;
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
                    let full: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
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
                        // the ground reads the camera picture itself (up to 640 px wide), not only the depth network's small copy
                        Some((&full, w, h)),
                    );
                }
                compact.push(format!("{} pictures in the memory", render::integrations()));
                line += &format!(
                    "memory {} pictures · {} · {} · drawing {:.0} ms ({} triangles from {} pictures) · pose {} · depth {} · classes {}\n",
                    render::integrations(),
                    render::scale_text(),
                    render::speed_text(
                        SPEED
                            .with(Cell::get)
                            .filter(|s| now() - s.1 < 8000.0)
                            .map(|s| s.0)
                    ),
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
                status_line(&format!("{} · {:.1} fps", compact.join(" · "), fps), false);
            } else {
                status_line("", false);
            }
            show_speed();
            Ok(())
        }
        .await;
        if let Err(e) = step {
            // the connection to the remote server is gone: the run waits (a video stands still) and asks again; Stop ends it. A refusal
            // (wrong token and so on) is not a lost connection and still ends the run with its message.
            if remote::wanted() && remote::is_connection_error(&e) {
                if from_file {
                    let v: web_sys::HtmlVideoElement = el("pc-video");
                    let _ = call(v.as_ref(), "pause", &[]);
                }
                status("Server lost. Retrying…", true);
                sleep(3000).await;
                continue;
            }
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
                Some(ema_f * (1.0 + power_rest()))
            });
        }
        // camera only: no network ran, so do not spin the CPU; about 60 pictures a second is plenty.
        // With networks the loop rests for a share of the time a picture took (setting Power), so the computer is not at full load all the time.
        sleep(if idle {
            16
        } else {
            (ema_f * power_rest()) as i32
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
    unet: bool,
) -> Result<String, JsValue> {
    gpu_train::self_test(
        steps as usize,
        tolerance,
        width as usize,
        extra as usize,
        unet,
    )
    .await
    .map_err(|e| JsValue::from_str(&e))
}

/// Browser test of the new network engine (`fsd-nn`): the ONNX file in `model`, run on the input (NCHW floats) by the CPU operators and by
/// the WebGPU kernels. Returns a JSON text with the times and how far the two outputs are apart.
#[cfg(feature = "gpu")]
#[wasm_bindgen]
pub async fn nn_selftest(
    model: Vec<u8>,
    input: Vec<f32>,
    shape: Vec<u32>,
    with_cpu: bool,
) -> Result<String, JsValue> {
    let fail = |e: String| JsValue::from_str(&e);
    let shape: Vec<usize> = shape.iter().map(|&v| v as usize).collect();
    let t0 = now();
    let m = fsd_nn::onnx::Model::from_bytes(&model).map_err(fail)?;
    let plan = fsd_nn::plan::Plan::new(&m, &shape).map_err(fail)?;
    let t_plan = now() - t0;
    let cpu = if with_cpu {
        let t = now();
        let out = plan.run(&input).map_err(fail)?;
        Some((out, now() - t))
    } else {
        None
    };
    let t = now();
    let gpu = std::sync::Arc::new(gpu_nn::Gpu::start().await.map_err(fail)?);
    let t_start = now() - t;
    let t = now();
    let runner = gpu_nn::GpuRunner::new(gpu.clone(), &plan).map_err(fail)?;
    let t_build = now() - t;
    let (passes, submissions) = runner.counts();
    let mut runs = vec![];
    let mut out = vec![];
    for _ in 0..2 {
        let t = now();
        out = runner.run(&input).await.map_err(fail)?;
        runs.push(now() - t);
    }
    let (maxdiff, lo, hi) = match &cpu {
        Some((c, _)) => (
            c.f()
                .map_err(fail)?
                .iter()
                .zip(&out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max),
            out.iter().cloned().fold(f32::MAX, f32::min),
            out.iter().cloned().fold(f32::MIN, f32::max),
        ),
        None => (
            f32::NAN,
            out.iter().cloned().fold(f32::MAX, f32::min),
            out.iter().cloned().fold(f32::MIN, f32::max),
        ),
    };
    Ok(format!(
        "{{\"adapter\":\"{}\",\"steps\":{},\"passes\":{},\"submissions\":{},\"weight_floats\":{},\"activation_floats\":{},\"plan_ms\":{:.0},\"cpu_ms\":{},\"gpu_start_ms\":{:.0},\"gpu_build_ms\":{:.0},\"gpu_run_ms\":[{:.0},{:.0}],\"max_abs_diff\":{},\"min\":{},\"max\":{}}}",
        gpu.adapter,
        plan.steps.len(),
        passes,
        submissions,
        runner.weight_floats,
        runner.activation_floats,
        t_plan,
        cpu.as_ref().map_or("null".to_string(), |c| format!("{:.0}", c.1)),
        t_start,
        t_build,
        runs[0],
        runs[1],
        if maxdiff.is_nan() { "null".to_string() } else { format!("{maxdiff:e}") },
        lo,
        hi
    ))
}
