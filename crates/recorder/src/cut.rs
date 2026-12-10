//! Video cutter page (`web/cutter.html`): pick a video, choose a start and an end, cut and save the piece.
//! A browser cannot cut a video file without decoding it again, so the chosen part is played and recorded with MediaRecorder:
//! a cut takes as long as the piece (30 s of video = 30 s of waiting) and the result is a fresh encode of the picture (no sound).

use crate::util::{call, doc, el, get, win};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    Blob, BlobEvent, BlobPropertyBag, HtmlElement, HtmlInputElement, HtmlVideoElement,
    MediaRecorder, MediaRecorderOptions, MediaStream,
};

const MIMES: [&str; 5] = [
    "video/mp4;codecs=avc1",
    "video/webm;codecs=vp9",
    "video/webm;codecs=vp8",
    "video/webm",
    "video/mp4",
];

thread_local! {
    static BUSY: Cell<bool> = const { Cell::new(false) };
    static CANCEL: Cell<bool> = const { Cell::new(false) };
    static NAME: RefCell<String> = const { RefCell::new(String::new()) };
    static URLS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

fn out(t: &str) {
    el::<HtmlElement>("ct-out").set_text_content(Some(t));
}

fn on(id: &str, event: &str, f: Box<dyn FnMut()>) {
    let c = Closure::<dyn FnMut()>::new(f);
    let target: web_sys::EventTarget = el::<HtmlElement>(id).into();
    let _ = target.add_event_listener_with_callback(event, c.as_ref().unchecked_ref());
    c.forget();
}

fn set_value(id: &str, v: f64) {
    el::<HtmlInputElement>(id).set_value(&format!("{v:.2}"));
}
fn value(id: &str) -> Option<f64> {
    el::<HtmlInputElement>(id)
        .value()
        .replace(',', ".")
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
}

pub fn mount() {
    on(
        "ct-file",
        "change",
        Box::new(|| {
            let Some(f) = el::<HtmlInputElement>("ct-file")
                .files()
                .and_then(|f| f.get(0))
            else {
                return;
            };
            NAME.with(|n| *n.borrow_mut() = f.name());
            if let Ok(u) = web_sys::Url::create_object_url_with_blob(&f) {
                let v: HtmlVideoElement = el("ct-video");
                v.set_src(&u);
                URLS.with(|x| x.borrow_mut().push(u));
                out("Loading the video…");
            }
        }),
    );
    on(
        "ct-video",
        "loadedmetadata",
        Box::new(|| {
            let v: HtmlVideoElement = el("ct-video");
            set_value("ct-start", 0.0);
            set_value("ct-end", v.duration());
            out(&format!(
                "{}x{}, {:.1} s. Move the picture to where the piece should begin and press Set start, then to where it ends and press Set end, then Cut.",
                v.video_width(),
                v.video_height(),
                v.duration()
            ));
        }),
    );
    on(
        "ct-set-start",
        "click",
        Box::new(|| {
            let v: HtmlVideoElement = el("ct-video");
            set_value("ct-start", v.current_time());
        }),
    );
    on(
        "ct-set-end",
        "click",
        Box::new(|| {
            let v: HtmlVideoElement = el("ct-video");
            set_value("ct-end", v.current_time());
        }),
    );
    on(
        "ct-goto-start",
        "click",
        Box::new(|| {
            if let Some(s) = value("ct-start") {
                el::<HtmlVideoElement>("ct-video").set_current_time(s);
            }
        }),
    );
    on(
        "ct-goto-end",
        "click",
        Box::new(|| {
            if let Some(s) = value("ct-end") {
                el::<HtmlVideoElement>("ct-video").set_current_time(s);
            }
        }),
    );
    on(
        "ct-stop",
        "click",
        Box::new(|| CANCEL.with(|c| c.set(true))),
    );
    on(
        "ct-cut",
        "click",
        Box::new(|| {
            if BUSY.with(|b| b.replace(true)) {
                return;
            }
            CANCEL.with(|c| c.set(false));
            let _ = el::<HtmlElement>("ct-cut").set_attribute("disabled", "");
            let _ = el::<HtmlElement>("ct-stop").remove_attribute("disabled");
            wasm_bindgen_futures::spawn_local(async {
                if let Err(e) = cut().await {
                    let msg = e.as_string().unwrap_or_else(|| {
                        format!(
                            "{} {}",
                            get(&e, "name").as_string().unwrap_or_default(),
                            get(&e, "message").as_string().unwrap_or_default()
                        )
                    });
                    out(&format!("Failed: {}", msg.trim()));
                }
                BUSY.with(|b| b.set(false));
                let _ = el::<HtmlElement>("ct-cut").remove_attribute("disabled");
                let _ = el::<HtmlElement>("ct-stop").set_attribute("disabled", "");
            });
        }),
    );
    out("Pick a video from the phone (an .mp4 or .webm, a ride from the recorder or any clip).");
}

async fn sleep(ms: i32) {
    let p = js_sys::Promise::new(&mut |res, _| {
        let _ = win().set_timeout_with_callback_and_timeout_and_arguments_0(&res, ms);
    });
    let _ = JsFuture::from(p).await;
}

/// Seeks and waits for the picture (or 5 s).
async fn seek(v: &HtmlVideoElement, t: f64) {
    let target: web_sys::EventTarget = v.clone().into();
    let p = js_sys::Promise::new(&mut |res, _| {
        let c = Closure::once_into_js(move || {
            let _ = res.call0(&JsValue::NULL);
        });
        let opts = web_sys::AddEventListenerOptions::new();
        opts.set_once(true);
        let _ = target.add_event_listener_with_callback_and_add_event_listener_options(
            "seeked",
            c.unchecked_ref(),
            &opts,
        );
    });
    v.set_current_time(t);
    let timeout = js_sys::Promise::new(&mut |res, _| {
        let _ = win().set_timeout_with_callback_and_timeout_and_arguments_0(&res, 5000);
    });
    let _ = JsFuture::from(js_sys::Promise::race(&js_sys::Array::of2(&p, &timeout))).await;
}

async fn cut() -> Result<(), JsValue> {
    let v: HtmlVideoElement = el("ct-video");
    let dur = v.duration();
    if !dur.is_finite() || dur <= 0.0 {
        return Err("Pick a video first.".into());
    }
    let start = value("ct-start").unwrap_or(0.0).clamp(0.0, dur);
    let end = value("ct-end").unwrap_or(dur).clamp(0.0, dur);
    if end - start < 0.2 {
        return Err("The end must be after the start.".into());
    }
    v.pause()?;
    seek(&v, start).await;
    // the picture of the video element as a stream (Firefox calls it mozCaptureStream)
    let stream: MediaStream = call(v.as_ref(), "captureStream", &[])
        .or_else(|_| call(v.as_ref(), "mozCaptureStream", &[]))?
        .dyn_into()
        .map_err(|_| JsValue::from_str("This browser cannot record a playing video."))?;
    let mime = MIMES
        .iter()
        .find(|m| MediaRecorder::is_type_supported(m))
        .copied()
        .unwrap_or("");
    let opts = MediaRecorderOptions::new();
    if !mime.is_empty() {
        opts.set_mime_type(mime);
    }
    opts.set_video_bits_per_second(8_000_000);
    let rec = MediaRecorder::new_with_media_stream_and_media_recorder_options(&stream, &opts)?;
    let chunks: Rc<RefCell<Vec<Blob>>> = Rc::new(RefCell::new(Vec::new()));
    let sink = chunks.clone();
    let on_data = Closure::<dyn FnMut(BlobEvent)>::new(move |e: BlobEvent| {
        if let Some(b) = e.data() {
            if b.size() > 0.0 {
                sink.borrow_mut().push(b);
            }
        }
    });
    rec.set_ondataavailable(Some(on_data.as_ref().unchecked_ref()));
    let stopped = js_sys::Promise::new(&mut |res, _| {
        let c = Closure::once_into_js(move || {
            let _ = res.call0(&JsValue::NULL);
        });
        rec.set_onstop(Some(c.unchecked_ref()));
    });
    rec.start_with_time_slice(1000)?;
    v.set_muted(true);
    let _ = JsFuture::from(v.play()?).await;
    // the piece plays at normal speed and is recorded
    loop {
        sleep(100).await;
        let t = v.current_time();
        out(&format!(
            "Cutting… {:.1} of {:.1} s (Stop ends it early)",
            (t - start).max(0.0),
            end - start
        ));
        if t >= end || v.ended() || CANCEL.with(Cell::get) {
            break;
        }
    }
    v.pause()?;
    let recorded = (v.current_time() - start).clamp(0.0, end - start);
    let _ = rec.request_data();
    let _ = rec.stop();
    let _ = JsFuture::from(stopped).await;
    rec.set_ondataavailable(None);
    drop(on_data);
    let parts = js_sys::Array::new();
    for b in chunks.borrow().iter() {
        parts.push(b);
    }
    if parts.length() == 0 {
        return Err("Nothing was recorded.".into());
    }
    let ty = mime.split(';').next().unwrap_or("video/webm");
    let ty = if ty.is_empty() { "video/webm" } else { ty };
    let o = BlobPropertyBag::new();
    o.set_type(ty);
    let blob = Blob::new_with_blob_sequence_and_options(&parts, &o)?;
    let url = web_sys::Url::create_object_url_with_blob(&blob)?;
    let ext = if ty.contains("mp4") { "mp4" } else { "webm" };
    let base = NAME.with(|n| n.borrow().clone());
    let base = base
        .rsplit_once('.')
        .map_or(base.as_str(), |(b, _)| b)
        .to_string();
    let name = format!("{base}-cut-{start:.1}-{:.1}.{ext}", start + recorded);
    let links = el::<HtmlElement>("ct-links");
    let a = doc().create_element("a")?;
    a.set_text_content(Some(&format!(
        "Save {name} ({:.1} s, {:.1} MB)",
        recorded,
        blob.size() / 1e6
    )));
    a.set_attribute("href", &url)?;
    a.set_attribute("download", &name)?;
    links.insert_before(&a, links.first_child().as_ref())?;
    URLS.with(|x| x.borrow_mut().push(url));
    out(&format!(
        "Done: {:.1} s recorded. Tap the link below to save it.",
        recorded
    ));
    Ok(())
}
