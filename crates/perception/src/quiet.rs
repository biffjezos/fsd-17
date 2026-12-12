//! Quiet view: a dark clock with the date, and a small media player for a YouTube playlist (previous, play or pause, stop, next).
//! The player is YouTube's own embedded player in an iframe, steered with the documented `postMessage` commands (`playVideo` and so on),
//! so no script from YouTube is loaded into the page. The playlist is a setting (an ID or a pasted link).

use crate::{call, doc, el, get, set_class, settings, status, win};
use std::cell::{Cell, RefCell};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{HtmlIFrameElement, HtmlInputElement};

/// The embed host (YouTube's privacy-enhanced domain).
const ORIGIN: &str = "https://www.youtube-nocookie.com";

thread_local! {
    static TIMER: Cell<Option<i32>> = const { Cell::new(None) };
    /// YouTube's player state: -1 not started, 0 ended, 1 playing, 2 paused, 3 buffering, 5 cued
    static STATE: Cell<i32> = const { Cell::new(-1) };
    static TITLE: RefCell<String> = const { RefCell::new(String::new()) };
    static FRAME: RefCell<Option<HtmlIFrameElement>> = const { RefCell::new(None) };
}

/// The playlist ID in a text: either the ID itself or a link with `list=<id>`.
pub fn playlist_id(text: &str) -> Option<String> {
    let t = text.trim();
    let raw = t.find("list=").map_or(t, |i| &t[i + 5..]);
    let id: String = raw
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    (id.len() >= 12).then_some(id)
}

fn saved_playlist() -> Option<String> {
    playlist_id(&settings::get("quiet-list"))
}

fn text_of(id: &str, text: &str) {
    el::<web_sys::HtmlElement>(id).set_text_content(Some(text));
}

fn fmt(date: &js_sys::Date, method: &str, opts: &[(&str, &str)]) -> String {
    let o = js_sys::Object::new();
    for (k, v) in opts {
        let _ = js_sys::Reflect::set(&o, &JsValue::from_str(k), &JsValue::from_str(v));
    }
    call(date, method, &[JsValue::UNDEFINED, o.into()])
        .ok()
        .and_then(|v| v.as_string())
        .unwrap_or_default()
}

fn tick() {
    let now = js_sys::Date::new_0();
    text_of(
        "q-time",
        &fmt(
            &now,
            "toLocaleTimeString",
            &[("hour", "2-digit"), ("minute", "2-digit")],
        ),
    );
    text_of(
        "q-date",
        &fmt(
            &now,
            "toLocaleDateString",
            &[
                ("weekday", "long"),
                ("day", "numeric"),
                ("month", "long"),
                ("year", "numeric"),
            ],
        ),
    );
}

/// The view is shown or left: the clock runs only while it is on screen.
pub fn show(on: bool) {
    set_class("stage", "quiet-on", on);
    if let Some(t) = TIMER.with(Cell::take) {
        win().clear_interval_with_handle(t);
    }
    if on {
        tick();
        let c = Closure::<dyn FnMut()>::new(tick);
        if let Ok(t) = win().set_interval_with_callback_and_timeout_and_arguments_0(
            c.as_ref().unchecked_ref(),
            1000,
        ) {
            TIMER.with(|x| x.set(Some(t)));
        }
        c.forget();
    }
}

fn refresh_player() {
    let st = STATE.with(Cell::get);
    let playing = st == 1 || st == 3;
    el::<web_sys::HtmlElement>("q-play").set_inner_html(if playing {
        "<i class=\"bi bi-pause-fill\"></i>"
    } else {
        "<i class=\"bi bi-play-fill\"></i>"
    });
    let title = TITLE.with(|t| t.borrow().clone());
    let text = if !title.is_empty() && st != 5 {
        title.as_str()
    } else {
        match st {
            0 => "Playlist ended",
            2 => "Paused",
            _ => "",
        }
    };
    text_of("q-title", text);
}

fn post(f: &HtmlIFrameElement, msg: &str) {
    if let Some(w) = f.content_window() {
        let _ = w.post_message(&JsValue::from_str(msg), ORIGIN);
    }
}

fn command(func: &str) {
    command_with(func, "[]");
}

fn command_with(func: &str, args: &str) {
    let f = FRAME.with(|f| f.borrow().clone());
    if let Some(f) = f {
        post(
            &f,
            &format!("{{\"event\":\"command\",\"func\":\"{func}\",\"args\":{args}}}"),
        );
    }
}

/// Shows the shuffle button as on or off and tells the player (the player only listens once it exists; it is told again when it starts).
fn apply_shuffle() {
    let on = settings::on("quiet-shuffle");
    set_class("q-shuffle", "on", on);
    let b = el::<web_sys::HtmlElement>("q-shuffle");
    let _ = b.set_attribute("aria-pressed", if on { "true" } else { "false" });
    let _ = b.set_attribute("title", if on { "Shuffle: on" } else { "Shuffle: off" });
    command_with("setShuffle", if on { "[true]" } else { "[false]" });
}

/// Makes the player when it does not exist yet (a tap on a player button counts as the gesture that lets it start by itself).
fn ensure_player() -> bool {
    if FRAME.with(|f| f.borrow().is_some()) {
        return true;
    }
    let Some(list) = saved_playlist() else {
        status(
            "Enter a YouTube playlist in Settings, Views, Quiet first",
            true,
        );
        crate::open_settings();
        crate::show_view_settings(5);
        return false;
    };
    let origin = win().location().origin().unwrap_or_default();
    let src = format!(
        "{ORIGIN}/embed/videoseries?list={list}&enablejsapi=1&playsinline=1&rel=0&autoplay=1&origin={}",
        String::from(js_sys::encode_uri_component(&origin))
    );
    let Ok(frame) = doc()
        .create_element("iframe")
        .and_then(|e| e.dyn_into::<HtmlIFrameElement>().map_err(Into::into))
    else {
        return false;
    };
    frame.set_src(&src);
    let _ = frame.set_attribute("allow", "autoplay; encrypted-media");
    // The page is cross-origin isolated (service worker: COOP + COEP credentialless, needed for the CPU threads). Such a page
    // blocks a cross-origin iframe unless the embedded document sends its own COEP/CORP headers; a `credentialless` iframe is
    // loaded without cookies and is allowed (Chrome 110+). Without it the player loaded only while the page was not isolated.
    let _ = frame.set_attribute("credentialless", "");
    // YouTube checks who embeds it; say it explicitly instead of relying on the browser default
    let _ = frame.set_attribute("referrerpolicy", "strict-origin-when-cross-origin");
    let _ = frame.set_attribute("title", "YouTube player");
    // once the page inside has loaded, ask it to send its events (title, state) to this page
    let on_load = Closure::<dyn FnMut()>::new(|| {
        let f = FRAME.with(|f| f.borrow().clone());
        if let Some(f) = f {
            post(
                &f,
                "{\"event\":\"listening\",\"id\":\"fsd17\",\"channel\":\"widget\"}",
            );
        }
    });
    frame.set_onload(Some(on_load.as_ref().unchecked_ref()));
    on_load.forget();
    let _ = el::<web_sys::HtmlElement>("yt-box").append_child(&frame);
    FRAME.with(|f| *f.borrow_mut() = Some(frame));
    STATE.with(|s| s.set(3));
    TITLE.with(|t| t.borrow_mut().clear());
    refresh_player();
    false // just created: it starts by itself (autoplay), the first tap needs no further command
}

fn drop_player() {
    FRAME.with(|f| {
        if let Some(f) = f.borrow_mut().take() {
            f.remove();
        }
    });
    STATE.with(|s| s.set(-1));
    TITLE.with(|t| t.borrow_mut().clear());
    refresh_player();
}

fn play_pause() {
    if !FRAME.with(|f| f.borrow().is_some()) {
        ensure_player();
        return;
    }
    command(if matches!(STATE.with(Cell::get), 1 | 3) {
        "pauseVideo"
    } else {
        "playVideo"
    });
}

fn step(func: &str) {
    if !FRAME.with(|f| f.borrow().is_some()) {
        ensure_player();
        return;
    }
    command(func);
}

fn stop() {
    command("stopVideo");
    STATE.with(|s| s.set(5));
    TITLE.with(|t| t.borrow_mut().clear());
    refresh_player();
}

/// A message from the YouTube page: player state and the title of the current video.
fn on_message(e: &web_sys::MessageEvent) {
    if !e.origin().starts_with("https://www.youtube") {
        return;
    }
    let Some(text) = e.data().as_string() else {
        return;
    };
    let Ok(v) = js_sys::JSON::parse(&text) else {
        return;
    };
    if !matches!(
        get(&v, "event").as_string().as_deref(),
        Some("infoDelivery" | "initialDelivery")
    ) {
        return;
    }
    if get(&v, "event").as_string().as_deref() == Some("initialDelivery") {
        apply_shuffle();
    }
    let info = get(&v, "info");
    if let Some(s) = get(&info, "playerState").as_f64() {
        STATE.with(|x| x.set(s as i32));
    }
    if let Some(t) = get(&get(&info, "videoData"), "title").as_string() {
        TITLE.with(|x| *x.borrow_mut() = t);
    }
    refresh_player();
}

pub(crate) fn apply_show(on: bool) {
    set_class("yt-box", "show", on);
}

pub fn init() {
    let on = |id: &str, f: Box<dyn FnMut()>| {
        let c = Closure::<dyn FnMut()>::new(f);
        el::<web_sys::HtmlElement>(id).set_onclick(Some(c.as_ref().unchecked_ref()));
        c.forget();
    };
    on("q-play", Box::new(play_pause));
    on("q-stop", Box::new(stop));
    on("q-prev", Box::new(|| step("previousVideo")));
    on("q-next", Box::new(|| step("nextVideo")));
    on(
        "q-shuffle",
        Box::new(|| {
            let now = !settings::on("quiet-shuffle");
            settings::set("quiet-shuffle", if now { "1" } else { "0" });
            apply_shuffle();
        }),
    );
    apply_shuffle();
    let msg =
        Closure::<dyn FnMut(web_sys::MessageEvent)>::new(|e: web_sys::MessageEvent| on_message(&e));
    let _ = win().add_event_listener_with_callback("message", msg.as_ref().unchecked_ref());
    msg.forget();
    let input: HtmlInputElement = el("q-list");
    if let Some(id) = saved_playlist() {
        input.set_value(&id);
    }
    on(
        "q-save",
        Box::new(|| {
            let text = el::<HtmlInputElement>("q-list").value();
            match playlist_id(&text) {
                Some(id) => {
                    settings::set("quiet-list", &id);
                    el::<HtmlInputElement>("q-list").set_value(&id);
                    drop_player();
                    status("Playlist saved. Press play in the Quiet view", false);
                }
                None => status("That is not a playlist ID or a link with list=…", true),
            }
        }),
    );
    apply_show(settings::on("quiet-show"));
    refresh_player();
}
