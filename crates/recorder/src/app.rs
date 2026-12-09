use crate::util::*;
use birdseye_core::log::{Frame, Gps, Meta, Record, LOG_VERSION};
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{
    Blob, BlobPropertyBag, DeviceMotionEvent, DeviceOrientationEvent, Event, EventTarget,
    HtmlVideoElement, MediaRecorder, MediaRecorderOptions, MediaStream,
};

type Shared = Rc<RefCell<Rec>>;
type EventFn = Closure<dyn FnMut(Event)>;

/// Mime types in order of preference. mp4/H.264 is hardware encoded on most phones; webm is the fallback.
const MIMES: [&str; 5] = [
    "video/mp4;codecs=avc1",
    "video/webm;codecs=vp9",
    "video/webm;codecs=vp8",
    "video/webm",
    "video/mp4",
];

struct Listener {
    target: EventTarget,
    name: &'static str,
    f: EventFn,
}

#[derive(Default)]
struct Rec {
    running: bool,
    starting: bool,
    start_t: f64,
    lines: Vec<String>,
    n_imu: u32,
    n_ori: u32,
    /// Events that arrived with every value null (what Chrome sends when a sensor is missing or blocked).
    n_empty: u32,
    /// Id of the live frame-callback loop; an older loop that wakes up in a later recording stops itself.
    frame_gen: u32,
    /// `deviceorientationabsolute` has delivered: a plain `deviceorientation` event that says absolute is then a duplicate.
    abs_seen: bool,
    n_dup_ori: u32,
    n_gps: u32,
    n_frame: u32,
    last_gps: Option<(f64, Option<f64>)>,
    presented_prev: u32,
    skipped: u32,
    chunks: Vec<Blob>,
    bytes: f64,
    mime: String,
    recorder: Option<MediaRecorder>,
    stream: Option<MediaStream>,
    watch: Option<JsValue>,
    wake: Option<JsValue>,
    listeners: Vec<Listener>,
    // closures that must outlive their registration
    keep: Vec<Box<dyn std::any::Any>>,
    urls: Vec<String>,
}

impl Rec {
    fn push(&mut self, r: Record) {
        self.lines.push(r.to_line());
    }
}

fn pad(n: u32) -> String {
    format!("{n:02}")
}
fn stamp() -> String {
    let d = js_sys::Date::new_0();
    format!(
        "{}{}{}-{}{}{}",
        d.get_full_year(),
        pad(d.get_month() + 1),
        pad(d.get_date()),
        pad(d.get_hours()),
        pad(d.get_minutes()),
        pad(d.get_seconds())
    )
}
fn set_text(id: &str, t: &str) {
    el::<web_sys::HtmlElement>(id).set_inner_text(t);
}
fn xyz3(o: &JsValue) -> Option<[Option<f64>; 3]> {
    if o.is_null() || o.is_undefined() {
        return None;
    }
    let v = [num(o, "x"), num(o, "y"), num(o, "z")];
    if v.iter().all(|x| x.is_none()) {
        None
    } else {
        Some(v)
    }
}

/// Camera sizes the CAMERA button cycles through (asked for as ideal values; the log records what the phone really gave).
const SIZES: [(f64, f64, &str); 3] = [
    (640.0, 480.0, "480p"),
    (1280.0, 720.0, "720p"),
    (1920.0, 1080.0, "1080p"),
];
thread_local! {
    static SIZE: std::cell::Cell<usize> = const { std::cell::Cell::new(1) };
    static FORCE30: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The commit this build was made from, set by `tools/build_web.sh` (and so by the Pages workflow).
pub const BUILD: &str = match option_env!("FSD_COMMIT") {
    Some(c) => c,
    None => "unstamped",
};

pub fn mount() {
    set_text("build", &format!("build {BUILD}"));
    let rec: Shared = Rc::new(RefCell::new(Rec::default()));
    let on = |id: &str, f: Box<dyn FnMut()>| {
        let c = Closure::<dyn FnMut()>::new(f);
        el::<web_sys::HtmlElement>(id).set_onclick(Some(c.as_ref().unchecked_ref()));
        c.forget();
    };
    {
        let r = rec.clone();
        on("start", Box::new(move || start(r.clone())));
    }
    {
        let r = rec.clone();
        on("stop", Box::new(move || stop(&r)));
    }
    {
        let r = rec.clone();
        on(
            "mark",
            Box::new(move || {
                let mut s = r.borrow_mut();
                if s.running {
                    let label = format!(
                        "mark {}",
                        s.lines
                            .iter()
                            .filter(|l| l.starts_with(r#"{"k":"mark""#))
                            .count()
                            + 1
                    );
                    s.push(Record::Mark { t: now(), label });
                }
            }),
        );
    }
    on(
        "cam",
        Box::new(|| {
            let i = (SIZE.with(std::cell::Cell::get) + 1) % SIZES.len();
            SIZE.with(|c| c.set(i));
            set_text("cam", &format!("Camera: {} (next recording)", SIZES[i].2));
        }),
    );
    set_text(
        "cam",
        &format!(
            "Camera: {} (next recording)",
            SIZES[SIZE.with(std::cell::Cell::get)].2
        ),
    );
    on(
        "fps",
        Box::new(|| {
            let f = !FORCE30.with(std::cell::Cell::get);
            FORCE30.with(|c| c.set(f));
            set_text(
                "fps",
                if f {
                    "Frame rate: 30 required"
                } else {
                    "Frame rate: automatic"
                },
            );
        }),
    );
    // report: copy it, or open a saved .jsonl log and check it
    on("copy", Box::new(copy_report));
    {
        let c = Closure::<dyn FnMut()>::new(open_log);
        el::<web_sys::HtmlElement>("open").set_onchange(Some(c.as_ref().unchecked_ref()));
        c.forget();
    }
    // status line
    let r = rec.clone();
    let tick = Closure::<dyn FnMut()>::new(move || refresh_status(&r));
    let _ = win()
        .set_interval_with_callback_and_timeout_and_arguments_0(tick.as_ref().unchecked_ref(), 500);
    tick.forget();
    set_text(
        "status",
        "Ready. Mount the phone, press Start, ride, press Stop, then save both files.",
    );
}

fn refresh_status(rec: &Shared) {
    let s = rec.borrow();
    if !s.running {
        return;
    }
    let secs = ((now() - s.start_t) / 1000.0).max(0.001);
    let m = secs as u32;
    let gps = match s.last_gps {
        Some((acc, spd)) => format!(
            "{} fixes (±{:.0} m, {})",
            s.n_gps,
            acc,
            spd.map_or("no speed".to_string(), |v| format!("{v:.1} m/s"))
        ),
        None => format!("{} fixes", s.n_gps),
    };
    let mut warn = String::new();
    if secs > 3.0 && s.n_imu == 0 {
        warn += &format!(
            "\n⚠ no motion sensor data ({} empty events: sensor missing or blocked)",
            s.n_empty
        );
    }
    if secs > 3.0 && s.n_frame == 0 {
        warn += "\n⚠ no video frames";
    }
    set_text(
        "status",
        &format!(
            "● REC {}:{:02}\nvideo {:.1} MB · frames {} ({:.0}/s, {} skipped)\nIMU {} ({:.0}/s) · orientation {} · GPS {}{}",
            m / 60,
            m % 60,
            s.bytes / 1e6,
            s.n_frame,
            s.n_frame as f64 / secs,
            s.skipped,
            s.n_imu,
            s.n_imu as f64 / secs,
            s.n_ori,
            gps,
            warn
        ),
    );
}

fn listen(
    rec: &Shared,
    target: &EventTarget,
    name: &'static str,
    mut f: impl FnMut(Event) + 'static,
) {
    let c: EventFn = Closure::new(move |e: Event| f(e));
    let _ = target.add_event_listener_with_callback(name, c.as_ref().unchecked_ref());
    rec.borrow_mut().listeners.push(Listener {
        target: target.clone(),
        name,
        f: c,
    });
}

fn start(rec: Shared) {
    if rec.borrow().running || rec.borrow().starting {
        return;
    }
    rec.borrow_mut().starting = true;
    el::<web_sys::HtmlElement>("links").set_inner_html("");
    set_text("status", "Asking for the camera…");
    wasm_bindgen_futures::spawn_local(async move {
        if let Err(e) = begin(&rec).await {
            let msg = e
                .as_string()
                .or_else(|| num(&e, "message").map(|_| String::new()))
                .unwrap_or_else(|| format!("{:?}", get(&e, "message")));
            set_text("status", &format!("Could not start: {msg}"));
            teardown(&rec);
        }
        rec.borrow_mut().starting = false;
    });
}

/// One `getUserMedia` request: an optional ideal size, and whether 30 fps is required (not just preferred).
async fn try_camera(size: Option<(f64, f64)>, force_fps: bool) -> Result<MediaStream, JsValue> {
    let (cam, vc) = (obj(), obj());
    let ideal = |v: f64| {
        let o = obj();
        set(&o, "ideal", v);
        o
    };
    set(&vc, "facingMode", {
        let o = obj();
        set(&o, "ideal", "environment");
        o
    });
    if let Some((w, h)) = size {
        set(&vc, "width", ideal(w));
        set(&vc, "height", ideal(h));
    }
    set(&vc, "frameRate", {
        let o = ideal(30.0);
        if force_fps {
            set(&o, "min", 30.0);
        }
        o
    });
    set(&cam, "video", vc);
    set(&cam, "audio", false);
    let devices = win().navigator().media_devices()?;
    let constraints: web_sys::MediaStreamConstraints = cam.unchecked_into();
    wasm_bindgen_futures::JsFuture::from(devices.get_user_media_with_constraints(&constraints)?)
        .await?
        .dyn_into()
}

fn err_text(e: &JsValue) -> String {
    let name = get(e, "name").as_string().unwrap_or_default();
    let msg = get(e, "message").as_string().unwrap_or_default();
    format!("{name} {msg}").trim().to_string()
}

/// What was asked (for the log), the ideal size, and whether 30 fps is required.
type Attempt = (String, Option<(f64, f64)>, bool);

/// Opens the camera as chosen on the buttons; when that fails, tries the next simpler request and says so in notes.
async fn open_camera() -> Result<(MediaStream, Vec<String>), JsValue> {
    let chosen = SIZE.with(std::cell::Cell::get);
    let force = FORCE30.with(std::cell::Cell::get);
    let sz = |i: usize| Some((SIZES[i].0, SIZES[i].1));
    let mut attempts: Vec<Attempt> = vec![(
        format!(
            "{}{}",
            SIZES[chosen].2,
            if force { " with 30 fps required" } else { "" }
        ),
        sz(chosen),
        force,
    )];
    if force {
        attempts.push((
            format!("{}, fps not required", SIZES[chosen].2),
            sz(chosen),
            false,
        ));
    }
    for i in [1usize, 0] {
        if i != chosen {
            attempts.push((format!("{} fallback", SIZES[i].2), sz(i), false));
        }
    }
    attempts.push(("no size asked".to_string(), None, false));
    let mut notes = vec![];
    let mut last = JsValue::from_str("no camera attempt made");
    for (n, (label, size, f)) in attempts.into_iter().enumerate() {
        match try_camera(size, f).await {
            Ok(stream) => {
                notes.push(format!(
                    "camera asked for {label}{}",
                    if n == 0 {
                        ""
                    } else {
                        " (the earlier requests failed)"
                    }
                ));
                return Ok((stream, notes));
            }
            Err(e) => {
                notes.push(format!("camera request '{label}' failed: {}", err_text(&e)));
                last = e;
                // a phone often needs a moment to release the camera
                let _ =
                    wasm_bindgen_futures::JsFuture::from(js_sys::Promise::new(&mut |res, _| {
                        let _ =
                            win().set_timeout_with_callback_and_timeout_and_arguments_0(&res, 300);
                    }))
                    .await;
            }
        }
    }
    Err(last)
}

async fn begin(rec: &Shared) -> Result<(), JsValue> {
    let video: HtmlVideoElement = el("video");
    // ---- camera (falls back to smaller sizes when the phone cannot start the chosen one)
    let (stream, camera_notes) = open_camera().await?;
    let track: web_sys::MediaStreamTrack = stream.get_video_tracks().get(0).dyn_into()?;
    let settings = track.get_settings();
    video.set_src_object(Some(&stream));
    video.set_muted(true);
    let _ = video.set_attribute("playsinline", "");
    let _ = wasm_bindgen_futures::JsFuture::from(video.play()?).await;

    // ---- recorder
    let mime = MIMES
        .iter()
        .find(|m| MediaRecorder::is_type_supported(m))
        .copied()
        .unwrap_or("");
    let opts = MediaRecorderOptions::new();
    if !mime.is_empty() {
        opts.set_mime_type(mime);
    }
    opts.set_video_bits_per_second(6_000_000);
    let recorder = MediaRecorder::new_with_media_stream_and_media_recorder_options(&stream, &opts)?;
    {
        let r = rec.clone();
        let c = Closure::<dyn FnMut(web_sys::BlobEvent)>::new(move |e: web_sys::BlobEvent| {
            if let Some(b) = e.data() {
                let mut s = r.borrow_mut();
                s.bytes += b.size();
                s.chunks.push(b);
            }
        });
        recorder.set_ondataavailable(Some(c.as_ref().unchecked_ref()));
        rec.borrow_mut().keep.push(Box::new(c));
        let r = rec.clone();
        let c = Closure::<dyn FnMut()>::new(move || finish(&r));
        recorder.set_onstop(Some(c.as_ref().unchecked_ref()));
        rec.borrow_mut().keep.push(Box::new(c));
    }

    // ---- reset state, write the header
    let t0 = now();
    {
        let mut s = rec.borrow_mut();
        *s = Rec {
            starting: true,
            running: true,
            start_t: t0,
            mime: mime.to_string(),
            recorder: Some(recorder.clone()),
            stream: Some(stream.clone()),
            keep: std::mem::take(&mut s.keep),
            // must survive the reset: an older frame loop compares against it to stop itself
            frame_gen: s.frame_gen,
            ..Rec::default()
        };
        let scr = win().screen()?;
        let angle = scr.orientation().angle().map_or(0.0, f64::from);
        let cam_desc = format!("facing={:?} {}", settings.get_facing_mode(), track.label());
        s.push(Record::Meta(Meta {
            v: LOG_VERSION,
            ua: win().navigator().user_agent().unwrap_or_default(),
            time_origin_ms: win().performance().map_or(0.0, |p| p.time_origin()),
            start_t: t0,
            screen_w: scr.width().unwrap_or(0) as f64,
            screen_h: scr.height().unwrap_or(0) as f64,
            screen_angle: angle,
            video_mime: mime.to_string(),
            video_w: settings.get_width().map(|v| v as f64),
            video_h: settings.get_height().map(|v| v as f64),
            video_fps: settings.get_frame_rate(),
            camera: Some(cam_desc),
        }));
        s.push(Record::Note {
            t: now(),
            text: format!("build {BUILD}"),
        });
        for text in camera_notes {
            s.push(Record::Note { t: now(), text });
        }
        if mime.is_empty() {
            s.push(Record::Note {
                t: t0,
                text: "MediaRecorder reports no supported mime type; using the browser default"
                    .into(),
            });
        }
    }
    recorder.start_with_time_slice(1000)?;

    install_sensors(rec);
    install_gps(rec);
    install_frame_loop(rec, &video);
    request_wake_lock(rec);
    {
        let w = win();
        let _ = el::<web_sys::HtmlElement>("start").set_attribute("disabled", "");
        let _ = el::<web_sys::HtmlElement>("stop").remove_attribute("disabled");
        let _ = el::<web_sys::HtmlElement>("mark").remove_attribute("disabled");
        let _ = w;
    }
    Ok(())
}

fn install_sensors(rec: &Shared) {
    let w: EventTarget = win().into();
    {
        // Chrome pauses sensors and camera in a hidden page; the note says when that happened.
        let d: EventTarget = doc().into();
        let r = rec.clone();
        listen(rec, &d, "visibilitychange", move |e| {
            let hidden = get(&doc().into(), "hidden").as_bool().unwrap_or(false);
            let text = if hidden {
                "page hidden"
            } else {
                "page visible"
            }
            .to_string();
            r.borrow_mut().push(Record::Note {
                t: e.time_stamp(),
                text,
            });
        });
    }
    {
        let r = rec.clone();
        listen(rec, &w, "devicemotion", move |e| {
            let tr = now();
            let Ok(e) = e.dyn_into::<DeviceMotionEvent>() else {
                return;
            };
            let rr = e.rotation_rate().map(|x| [x.alpha(), x.beta(), x.gamma()]);
            let acc = e.acceleration().and_then(|a| xyz3(&a.into()));
            let acg = e
                .acceleration_including_gravity()
                .and_then(|a| xyz3(&a.into()));
            let iv = e.interval().filter(|v| v.is_finite() && *v > 0.0);
            let mut s = r.borrow_mut();
            if !s.running {
                return;
            }
            if rr.is_some_and(|x| x.iter().any(Option::is_some)) || acc.is_some() || acg.is_some() {
                s.n_imu += 1;
            } else {
                s.n_empty += 1;
            }
            s.push(Record::Imu {
                t: e.time_stamp(),
                tr,
                interval: iv,
                rot: rr,
                acc,
                acg,
            });
        });
    }
    for name in ["deviceorientationabsolute", "deviceorientation"] {
        let r = rec.clone();
        listen(rec, &w, name, move |e| {
            let tr = now();
            let Ok(e) = e.dyn_into::<DeviceOrientationEvent>() else {
                return;
            };
            let mut s = r.borrow_mut();
            if !s.running {
                return;
            }
            if name == "deviceorientationabsolute" {
                s.abs_seen = true;
            } else if s.abs_seen && e.absolute() {
                // same compass-based data again (a phone without gyro sends it twice): not logged
                s.n_dup_ori += 1;
                return;
            }
            if e.alpha().is_some() || e.beta().is_some() || e.gamma().is_some() {
                s.n_ori += 1;
            } else {
                s.n_empty += 1;
            }
            s.push(Record::Ori {
                t: e.time_stamp(),
                tr,
                absolute: e.absolute(),
                src: Some(name.to_string()),
                a: e.alpha(),
                b: e.beta(),
                g: e.gamma(),
            });
        });
    }
    if let Ok(scr) = win().screen() {
        let o: EventTarget = scr.orientation().into();
        let r = rec.clone();
        listen(rec, &o, "change", move |e| {
            let t = e.time_stamp();
            let angle = win()
                .screen()
                .ok()
                .and_then(|s| s.orientation().angle().ok())
                .map_or(0.0, f64::from);
            r.borrow_mut().push(Record::Screen { t, angle });
        });
    }
}

fn install_gps(rec: &Shared) {
    let Ok(geo) = win().navigator().geolocation() else {
        rec.borrow_mut().push(Record::Note {
            t: now(),
            text: "no geolocation API".into(),
        });
        return;
    };
    let geo: JsValue = geo.into();
    let r = rec.clone();
    let ok = Closure::<dyn FnMut(JsValue)>::new(move |p: JsValue| {
        let tr = now();
        let c = get(&p, "coords");
        let epoch = num(&p, "timestamp").unwrap_or(0.0);
        let origin = win().performance().map_or(0.0, |x| x.time_origin());
        let (Some(lat), Some(lon)) = (num(&c, "latitude"), num(&c, "longitude")) else {
            return;
        };
        let g = Gps {
            t: epoch - origin,
            tr,
            epoch_ms: epoch,
            lat,
            lon,
            acc: num(&c, "accuracy"),
            alt: num(&c, "altitude"),
            alt_acc: num(&c, "altitudeAccuracy"),
            spd: num(&c, "speed"),
            hdg: num(&c, "heading"),
        };
        let mut s = r.borrow_mut();
        if !s.running {
            return;
        }
        s.n_gps += 1;
        s.last_gps = Some((g.acc.unwrap_or(0.0), g.spd));
        s.push(Record::Gps(g));
    });
    let r = rec.clone();
    let err = Closure::<dyn FnMut(JsValue)>::new(move |e: JsValue| {
        let what = match num(&e, "code") {
            Some(1.0) => "permission denied",
            Some(2.0) => "position unavailable",
            Some(3.0) => "timed out without a fix",
            _ => "unknown error",
        };
        let text = format!(
            "gps: {what} ({})",
            get(&e, "message").as_string().unwrap_or_default()
        );
        r.borrow_mut().push(Record::Note { t: now(), text });
    });
    let opts = obj();
    set(&opts, "enableHighAccuracy", true);
    set(&opts, "maximumAge", 0.0);
    set(&opts, "timeout", 15000.0);
    match call(
        &geo,
        "watchPosition",
        &[ok.as_ref().clone(), err.as_ref().clone(), opts],
    ) {
        Ok(id) => rec.borrow_mut().watch = Some(id),
        Err(e) => rec.borrow_mut().push(Record::Note {
            t: now(),
            text: format!("watchPosition failed: {:?}", e.as_string()),
        }),
    }
    let mut s = rec.borrow_mut();
    s.keep.push(Box::new(ok));
    s.keep.push(Box::new(err));
}

fn install_frame_loop(rec: &Shared, video: &HtmlVideoElement) {
    type Slot = Rc<RefCell<Option<Closure<dyn FnMut(f64, JsValue)>>>>;
    let slot: Slot = Rc::new(RefCell::new(None));
    let register = {
        let v: JsValue = video.clone().into();
        let slot = slot.clone();
        move || {
            if let Some(c) = slot.borrow().as_ref() {
                let _ = call(&v, "requestVideoFrameCallback", &[c.as_ref().clone()]);
            }
        }
    };
    if get(video, "requestVideoFrameCallback").is_undefined() {
        rec.borrow_mut().push(Record::Note {
            t: now(),
            text: "requestVideoFrameCallback is not available: no per-frame timestamps".into(),
        });
        return;
    }
    let r = rec.clone();
    let again = register.clone();
    let gen = {
        let mut s = rec.borrow_mut();
        s.frame_gen += 1;
        s.frame_gen
    };
    *slot.borrow_mut() = Some(Closure::new(move |cb_now: f64, md: JsValue| {
        {
            let mut s = r.borrow_mut();
            if s.frame_gen != gen || !s.running {
                return;
            }
            let n = num(&md, "presentedFrames").unwrap_or(0.0) as u32;
            if s.n_frame > 0 && n > s.presented_prev + 1 {
                s.skipped += n - s.presented_prev - 1;
            }
            s.presented_prev = n;
            s.n_frame += 1;
            s.push(Record::Frame(Frame {
                t: cb_now,
                n,
                mt: num(&md, "mediaTime").unwrap_or(0.0),
                ct: num(&md, "captureTime"),
                rt: num(&md, "receiveTime"),
                pt: num(&md, "presentationTime").unwrap_or(0.0),
                w: num(&md, "width"),
                h: num(&md, "height"),
            }));
        }
        again();
    }));
    register();
    // the closure lives as long as the page (one small allocation per recording)
    std::mem::forget(slot);
}

fn request_wake_lock(rec: &Shared) {
    let nav: JsValue = win().navigator().into();
    let wl = get(&nav, "wakeLock");
    if wl.is_undefined() {
        rec.borrow_mut().push(Record::Note {
            t: now(),
            text: "no wake lock: the screen may turn off and stop the camera".into(),
        });
        return;
    }
    let r = rec.clone();
    wasm_bindgen_futures::spawn_local(async move {
        let res = match call(&wl, "request", &[JsValue::from_str("screen")]) {
            Ok(p) => wasm_bindgen_futures::JsFuture::from(js_sys::Promise::from(p)).await,
            Err(e) => Err(e),
        };
        let mut s = r.borrow_mut();
        match res {
            Ok(sentinel) => s.wake = Some(sentinel),
            Err(e) => s.push(Record::Note {
                t: now(),
                text: format!("wake lock refused: {:?}", get(&e, "message").as_string()),
            }),
        }
    });
}

fn stop(rec: &Shared) {
    let rc = {
        let mut s = rec.borrow_mut();
        if !s.running {
            return;
        }
        s.running = false;
        s.recorder.clone()
    };
    set_text("status", "Finishing the video…");
    // the recorder's `stop` event fires after the last chunk; `finish` then builds the files
    match rc {
        Some(r) if r.state() != web_sys::RecordingState::Inactive => {
            let _ = r.stop();
        }
        _ => finish(rec),
    }
}

/// Runs when the recorder has delivered its last chunk.
fn finish(rec: &Shared) {
    let (chunks, lines, mime, secs, n) = {
        let mut s = rec.borrow_mut();
        s.running = false;
        (
            std::mem::take(&mut s.chunks),
            std::mem::take(&mut s.lines),
            s.mime.clone(),
            (now() - s.start_t) / 1000.0,
            (s.n_frame, s.n_imu, s.n_ori, s.n_gps),
        )
    };
    teardown(rec);
    let make = |parts: js_sys::Array, ty: &str| -> Option<String> {
        let o = BlobPropertyBag::new();
        o.set_type(ty);
        let b = Blob::new_with_blob_sequence_and_options(&parts, &o).ok()?;
        web_sys::Url::create_object_url_with_blob(&b).ok()
    };
    let video_parts = js_sys::Array::new();
    for c in &chunks {
        video_parts.push(c);
    }
    let video_ty = mime.split(';').next().unwrap_or("video/webm").to_string();
    let ext = if video_ty.contains("mp4") {
        "mp4"
    } else {
        "webm"
    };
    let log_text = lines.join("\n") + "\n";
    let log_blob = {
        let o = BlobPropertyBag::new();
        o.set_type("application/x-ndjson");
        let parts = js_sys::Array::of1(&JsValue::from_str(&log_text));
        Blob::new_with_str_sequence_and_options(&parts, &o)
            .ok()
            .and_then(|b| web_sys::Url::create_object_url_with_blob(&b).ok())
    };
    let video_url = make(video_parts, &video_ty);
    let id = stamp();
    let links = el::<web_sys::HtmlElement>("links");
    links.set_inner_html("");
    let mut urls = vec![];
    for (url, name, label) in [
        (video_url, format!("ride-{id}.{ext}"), "video"),
        (log_blob, format!("ride-{id}.jsonl"), "sensor log"),
    ] {
        if let Some(u) = url {
            if let Ok(a) = doc().create_element("a") {
                a.set_text_content(Some(&format!("Save {label}: {name}")));
                let _ = a.set_attribute("href", &u);
                let _ = a.set_attribute("download", &name);
                let _ = links.append_child(&a);
                urls.push(u);
            }
        }
    }
    rec.borrow_mut().urls = urls;
    show_report(&birdseye_core::report::report(&log_text));
    set_text("status", &format!("Stopped after {:.0} s: {} frames, {} IMU, {} orientation, {} GPS fixes.\nTap both links below to save them (video + sensor log belong together).", secs, n.0, n.1, n.2, n.3));
    let _ = el::<web_sys::HtmlElement>("start").remove_attribute("disabled");
    let _ = el::<web_sys::HtmlElement>("stop").set_attribute("disabled", "");
    let _ = el::<web_sys::HtmlElement>("mark").set_attribute("disabled", "");
}

/// Release everything that keeps the camera, sensors and screen busy.
fn teardown(rec: &Shared) {
    let (stream, listeners, watch, wake) = {
        let mut s = rec.borrow_mut();
        s.running = false;
        (
            s.stream.take(),
            std::mem::take(&mut s.listeners),
            s.watch.take(),
            s.wake.take(),
        )
    };
    if let Some(st) = stream {
        let tracks = st.get_tracks();
        for i in 0..tracks.length() {
            if let Ok(t) = tracks.get(i).dyn_into::<web_sys::MediaStreamTrack>() {
                t.stop();
            }
        }
    }
    for l in listeners {
        let _ = l
            .target
            .remove_event_listener_with_callback(l.name, l.f.as_ref().unchecked_ref());
    }
    if let (Some(id), Ok(geo)) = (watch, win().navigator().geolocation()) {
        let _ = call(&geo.into(), "clearWatch", &[id]);
    }
    if let Some(w) = wake {
        let _ = call(&w, "release", &[]);
    }
    let video: HtmlVideoElement = el("video");
    video.set_src_object(None);
    let _ = el::<web_sys::HtmlElement>("start").remove_attribute("disabled");
}

fn show_report(text: &str) {
    set_text("report", text);
    let _ = el::<web_sys::HtmlElement>("report-box").remove_attribute("hidden");
}

/// Copies the report text so it can be pasted into a message.
fn copy_report() {
    let text = el::<web_sys::HtmlElement>("report")
        .text_content()
        .unwrap_or_default();
    let clip = get(&win().navigator().into(), "clipboard");
    let ok = call(&clip, "writeText", &[JsValue::from_str(&text)]).is_ok();
    el::<web_sys::HtmlElement>("copy").set_text_content(Some(if ok {
        "Copied"
    } else {
        "Copy failed: select the text instead"
    }));
}

/// The file picker changed: read the chosen `.jsonl` and show its report.
fn open_log() {
    let input: web_sys::HtmlInputElement = el("open");
    let Some(file) = input.files().and_then(|f| f.get(0)) else {
        return;
    };
    let name = file.name();
    wasm_bindgen_futures::spawn_local(async move {
        let promise = call(file.as_ref(), "text", &[]).map(js_sys::Promise::from);
        let text = match promise {
            Ok(p) => wasm_bindgen_futures::JsFuture::from(p).await,
            Err(e) => Err(e),
        };
        match text.ok().and_then(|t| t.as_string()) {
            Some(t) => show_report(&format!("{name}\n{}", birdseye_core::report::report(&t))),
            None => show_report(&format!("{name}: could not read this file")),
        }
    });
}
