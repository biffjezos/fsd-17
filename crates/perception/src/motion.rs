//! Camera motion from the picture (plan step 3, experimental, Settings, Motion): the tracker and solver of `birdseye_core::ego`
//! run at camera rate on a small grey copy of the picture, with the depth of the last finished depth network pass
//! (stale by up to the network time: measured to cost nothing up to about 1 s, see CLAUDE.md). The result is the camera's
//! turning (yaw, pitch, roll) and path since Live was pressed; it is shown in About, Statistics.
//! Not validated on a ride: the numbers are for measuring speed and sanity on the phone, nothing is drawn from them yet.
use crate::{call, now};
use birdseye_core::ego::{Depth, Estimator, Track};
use birdseye_core::vo::Gray;
use std::cell::{Cell, RefCell};
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement};

const KEY: &str = "fsd-motion";
/// The short side of the picture the tracker works on (the oracle clips were 360).
const SHORT_SIDE: f64 = 360.0;
/// Horizontal field of view of the long side of the camera picture, degrees (A4 measurement, see CLAUDE.md T14).
const LONG_SIDE_FOV: f64 = 68.8;
/// Calibration hook (localStorage, degrees): replaces the field of view above, for measurements with a camera of another shape.
const FOV_KEY: &str = "fsd-fov-long";

fn long_side_fov() -> f64 {
    crate::storage()
        .and_then(|s| s.get_item(FOV_KEY).ok().flatten())
        .and_then(|v| v.parse().ok())
        .unwrap_or(LONG_SIDE_FOV)
}

struct State {
    est: Estimator,
    track: Track,
    depth: Option<Depth>,
    fresh: bool,
    size: (usize, usize),
    n: u32,
    ms_sum: f64,
    ms_last: f64,
    inl_ema: f64,
    started: f64,
    grab_ms: f64,
    /// pictures that got no answer because no depth had arrived yet (the rest of the misses: too few tracked points or the fit failed)
    no_depth: u32,
    last_step_t: f64,
}

thread_local! {
    static S: RefCell<Option<State>> = const { RefCell::new(None) };
    static CANVAS: RefCell<Option<(HtmlCanvasElement, CanvasRenderingContext2d)>> = const { RefCell::new(None) };
    static LAST_T: Cell<f64> = const { Cell::new(-1.0) };
}

/// Whether the tracker should run: the Settings button, or the Render view (which needs the pose to place what it sees).
pub fn wanted() -> bool {
    enabled() || crate::render_view()
}

/// The Settings button: motion on or off (off by default).
pub fn enabled() -> bool {
    crate::storage()
        .and_then(|s| s.get_item(KEY).ok().flatten())
        .as_deref()
        == Some("on")
}

pub fn set_enabled(on: bool) {
    if let Some(s) = crate::storage() {
        let _ = s.set_item(KEY, if on { "on" } else { "off" });
    }
}

/// Forget the pose (Live starts or stops).
pub fn reset() {
    S.with(|s| *s.borrow_mut() = None);
    LAST_T.with(|t| t.set(-1.0));
}

/// A finished depth pass (`size` x `size` metres, the network's square grid): used from the next picture on.
pub fn set_depth(z: &[f32], size: usize) {
    S.with(|s| {
        let mut s = s.borrow_mut();
        // the first depth can arrive before the first picture was tracked: keep it for then
        let st = s.get_or_insert_with(|| State::new((0, 0)));
        st.depth = Some(Depth {
            w: size,
            h: size,
            z: z.to_vec(),
        });
        st.fresh = true;
    });
}

impl State {
    fn new(size: (usize, usize)) -> State {
        let mut est = Estimator::new(60.0);
        est.rel_err = 0.3;
        State {
            est,
            track: Track::new(),
            depth: None,
            fresh: false,
            size,
            n: 0,
            ms_sum: 0.0,
            ms_last: 0.0,
            inl_ema: 0.0,
            started: now(),
            grab_ms: 0.0,
            no_depth: 0,
            last_step_t: 0.0,
        }
    }
}

fn motion_canvas(w: u32, h: u32) -> Result<CanvasRenderingContext2d, JsValue> {
    CANVAS.with(|c| {
        let mut c = c.borrow_mut();
        if c.is_none() {
            let cv: HtmlCanvasElement = crate::doc().create_element("canvas")?.dyn_into()?;
            // read back every picture: tell the browser, so it keeps the canvas in memory and not on the graphics card
            let opts = js_sys::Object::new();
            js_sys::Reflect::set(&opts, &"willReadFrequently".into(), &true.into())?;
            let ctx: CanvasRenderingContext2d = cv
                .get_context_with_context_options("2d", &opts)?
                .ok_or("no 2d canvas")?
                .dyn_into()?;
            *c = Some((cv, ctx));
        }
        let (cv, ctx) = c.as_ref().expect("just made");
        if cv.width() != w || cv.height() != h {
            cv.set_width(w);
            cv.set_height(h);
        }
        Ok(ctx.clone())
    })
}

/// Tracks the current picture of the video element if it is a new one. Returns whether a step was made.
pub fn step(video: &web_sys::HtmlVideoElement) -> Result<bool, JsValue> {
    // a new picture: the browser counts the frames it presented (currentTime also moves between frames)
    let t = call(video.as_ref(), "getVideoPlaybackQuality", &[])
        .ok()
        .and_then(|q| js_sys::Reflect::get(&q, &"totalVideoFrames".into()).ok())
        .and_then(|n| n.as_f64())
        .unwrap_or_else(|| video.current_time());
    if t == LAST_T.with(Cell::get) || video.video_width() == 0 {
        return Ok(false);
    }
    LAST_T.with(|l| l.set(t));
    let (vw, vh) = (video.video_width() as f64, video.video_height() as f64);
    let scale = (SHORT_SIDE / vw.min(vh)).min(1.0);
    let (w, h) = (((vw * scale) as u32).max(16), ((vh * scale) as u32).max(16));
    let t_grab = now();
    let ctx = motion_canvas(w, h)?;
    let source: JsValue = video.clone().into();
    call(
        ctx.as_ref(),
        "drawImage",
        &[
            source,
            0.0.into(),
            0.0.into(),
            (w as f64).into(),
            (h as f64).into(),
        ],
    )?;
    let rgba = ctx.get_image_data(0.0, 0.0, w as f64, h as f64)?.data().0;
    let grab_ms = now() - t_grab;
    let t0 = now();
    let gray = Gray::from_rgba(w as usize, h as usize, &rgba);
    S.with(|s| {
        let mut s = s.borrow_mut();
        let st = s.get_or_insert_with(|| State::new((w as usize, h as usize)));
        if st.size != (w as usize, h as usize) {
            // the picture changed shape (screen turned): start again, keeping the depth
            let depth = st.depth.take();
            *st = State::new((w as usize, h as usize));
            st.depth = depth;
            st.fresh = st.depth.is_some();
        }
        // field of view of the picture width from the long side's
        let long = w.max(h) as f64;
        st.est.hfov_deg = (2.0
            * ((long_side_fov() / 2.0).to_radians().tan() * w as f64 / long).atan())
        .to_degrees() as f32;
        if st.depth.is_none() {
            st.no_depth += 1;
        }
        let depth = if st.fresh { st.depth.clone() } else { None };
        st.fresh = false;
        let out = st.est.push(gray, depth);
        // gravity (the phone's accelerometer) bounds pitch and roll; the time constant is 1.7 s whatever the picture rate
        // a video file was not filmed by this phone: its tilt sensor says nothing about the picture
        let up = if crate::source_is_file() {
            None
        } else {
            crate::gravity::up()
        };
        if st.n == 0 {
            if let Some(u) = up {
                st.track = Track::with_up(&u);
            }
        }
        let t_now = now();
        let dt = ((t_now - st.last_step_t) / 1000.0).clamp(0.0, 1.0);
        st.last_step_t = t_now;
        let gain = 1.0 - (-dt / 1.7).exp();
        st.track.add(out.as_ref(), up.as_ref().map(|u| (u, gain)));
        if let Some(o) = &out {
            let share = o.inliers as f64 / o.tracked.max(1) as f64;
            st.inl_ema = if st.inl_ema == 0.0 {
                share
            } else {
                st.inl_ema * 0.9 + share * 0.1
            };
        }
        let ms = now() - t0;
        st.n += 1;
        st.ms_sum += ms;
        st.ms_last = ms;
        st.grab_ms = if st.n == 1 {
            grab_ms
        } else {
            st.grab_ms * 0.9 + grab_ms * 0.1
        };
    });
    Ok(true)
}

/// True when the tracker's pitch and roll are tied to the phone's own gravity (live camera on a phone that reports its orientation).
pub fn uses_gravity() -> bool {
    !crate::source_is_file() && crate::gravity::up().is_some()
}

/// The camera pose now (camera-to-world rotation with y up when gravity is known, position in the depth network's units) and the horizontal
/// field of view of a picture of `w` x `h`.
pub fn pose() -> Option<(birdseye_core::ego::M3, birdseye_core::ego::V3)> {
    S.with(|s| s.borrow().as_ref().map(|st| (st.track.r, st.track.p)))
}

/// Field of view of the picture width from the long side's.
pub fn hfov_deg(w: f64, h: f64) -> f64 {
    let long = w.max(h);
    (2.0 * ((long_side_fov() / 2.0).to_radians().tan() * w / long).atan()).to_degrees()
}

/// For the statistics.
pub fn text() -> String {
    if !wanted() {
        return "off (Settings, Motion)".into();
    }
    S.with(|s| match s.borrow().as_ref() {
        Some(st) if st.n > 0 => {
            let (yaw, pitch, roll) = st.track.yaw_pitch_roll();
            let secs = (now() - st.started) / 1000.0;
            format!(
                "{} steps, {} pictures without answer ({} of them before any depth existed), {:.1} pictures/s over {:.0} s · {:.0} ms each (last {:.0}), picture grab {:.0} ms · inliers {:.0} %\nturned yaw {yaw:+.0}°, pitch {pitch:+.0}°, roll {roll:+.0}° · path {:.1} (depth units)\nno gravity or GPS correction yet, depth only as fresh as the network",
                st.track.steps,
                st.track.missed,
                st.no_depth,
                st.n as f64 / secs.max(0.001),
                secs,
                st.ms_sum / st.n as f64,
                st.ms_last,
                st.grab_ms,
                st.inl_ema * 100.0,
                st.track.path,
            )
        }
        _ => "waiting for the first pictures".into(),
    })
}
