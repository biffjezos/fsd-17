//! Replay page: pick a recorded video (and the ride's sensor log), measure the camera's rotation from the picture
//! alone (`birdseye_core::vo`) and compare it with the phone's compass (`birdseye_core::orient`).
//! All logic is Rust; the page only holds static markup (`web/replay.html`).

use crate::util::*;
use birdseye_core::log::{parse, Record};
use birdseye_core::orient::{agreement, az_at, bearing_series};
use birdseye_core::vo::{pitch_deg, yaw_deg, Estimator, Gray};
use std::cell::Cell;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement, HtmlInputElement, HtmlVideoElement};

const FOVS: [f32; 4] = [60.0, 70.0, 80.0, 90.0];
/// Seconds of video between two analysed frames.
const STEPS: [f64; 3] = [0.2, 0.1, 0.05];
/// Width of the working image the motion is measured on.
const WORK_W: u32 = 320;

thread_local! {
    static FOV: Cell<usize> = const { Cell::new(1) };
    static STEP: Cell<usize> = const { Cell::new(1) };
    static BUSY: Cell<bool> = const { Cell::new(false) };
}

fn out(text: &str) {
    el::<web_sys::HtmlElement>("rv-out").set_text_content(Some(text));
}

pub fn mount() {
    el::<web_sys::HtmlElement>("build")
        .set_text_content(Some(&format!("build {}", crate::app::BUILD)));
    let on = |id: &str, f: Box<dyn FnMut()>| {
        let c = Closure::<dyn FnMut()>::new(f);
        el::<web_sys::HtmlElement>(id).set_onclick(Some(c.as_ref().unchecked_ref()));
        c.forget();
    };
    let label = || {
        set_label(
            "rv-fov",
            &format!("Field of view assumed: {:.0}°", FOVS[FOV.with(Cell::get)]),
        );
        set_label(
            "rv-step",
            &format!("Step: every {:.0} ms", STEPS[STEP.with(Cell::get)] * 1000.0),
        );
    };
    label();
    on(
        "rv-fov",
        Box::new(move || {
            FOV.with(|c| c.set((c.get() + 1) % FOVS.len()));
            label();
        }),
    );
    on(
        "rv-step",
        Box::new(move || {
            STEP.with(|c| c.set((c.get() + 1) % STEPS.len()));
            label();
        }),
    );
    on("rv-go", Box::new(go));
    out("Pick a video (an .mp4 or .webm from the recorder, or any clip). If you also pick the ride's sensor log (.jsonl), the result is compared with the phone's compass.");
}

fn set_label(id: &str, t: &str) {
    el::<web_sys::HtmlElement>(id).set_text_content(Some(t));
}

fn first_file(id: &str) -> Option<web_sys::File> {
    el::<HtmlInputElement>(id).files().and_then(|f| f.get(0))
}

fn go() {
    if BUSY.with(Cell::get) {
        return;
    }
    let Some(video) = first_file("rv-video-file") else {
        out("Choose a video first.");
        return;
    };
    let log = first_file("rv-log-file");
    BUSY.with(|b| b.set(true));
    let _ = el::<web_sys::HtmlElement>("rv-go").set_attribute("disabled", "");
    wasm_bindgen_futures::spawn_local(async move {
        if let Err(e) = run(video, log).await {
            out(&format!(
                "Failed: {}",
                e.as_string().unwrap_or_else(|| err_text(&e))
            ));
        }
        BUSY.with(|b| b.set(false));
        let _ = el::<web_sys::HtmlElement>("rv-go").remove_attribute("disabled");
    });
}

fn err_text(e: &JsValue) -> String {
    let name = get(e, "name").as_string().unwrap_or_default();
    let msg = get(e, "message").as_string().unwrap_or_default();
    format!("{name} {msg}").trim().to_string()
}

/// Resolves when `target` fires `event` once, or after `timeout_ms` (then `Err`).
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
    let raced = JsFuture::from(js_sys::Promise::race(&js_sys::Array::of2(&p, &timeout))).await?;
    let _ = raced;
    Ok(())
}

async fn seek(v: &HtmlVideoElement, t: f64) -> Result<(), JsValue> {
    let target: web_sys::EventTarget = v.clone().into();
    once(&target, "seeked", 5000, || v.set_current_time(t)).await
}

fn canvas(w: u32, h: u32) -> Result<(HtmlCanvasElement, CanvasRenderingContext2d), JsValue> {
    let c: HtmlCanvasElement = doc().create_element("canvas")?.dyn_into()?;
    c.set_width(w);
    c.set_height(h);
    let opts = obj();
    set(&opts, "willReadFrequently", true);
    let ctx: CanvasRenderingContext2d = c
        .get_context_with_context_options("2d", &opts)?
        .ok_or("no 2d canvas")?
        .dyn_into()?;
    Ok((c, ctx))
}

/// The picture area of the video: black bars (letterbox/pillarbox) are cut off. Looks at a few frames spread over the clip.
async fn find_picture(v: &HtmlVideoElement, dur: f64) -> Result<(f64, f64, f64, f64), JsValue> {
    let (vw, vh) = (v.video_width() as f64, v.video_height() as f64);
    let scale = (640.0 / vw).min(1.0);
    let (w, h) = ((vw * scale) as u32, (vh * scale) as u32);
    let (_c, ctx) = canvas(w, h)?;
    let mut bars = hmmly_image::bars::Bars::new(w as usize, h as usize)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    for f in [0.1, 0.3, 0.5, 0.7, 0.9] {
        seek(v, dur * f).await?;
        ctx.draw_image_with_html_video_element_and_dw_and_dh(v, 0.0, 0.0, w as f64, h as f64)?;
        let data = ctx.get_image_data(0.0, 0.0, w as f64, h as f64)?.data().0;
        bars.add(&data)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
    }
    let (l, t, pw, ph) = bars.picture();
    let inv = 1.0 / scale;
    Ok((
        l as f64 * inv,
        t as f64 * inv,
        pw as f64 * inv,
        ph as f64 * inv,
    ))
}

struct Step {
    t_ms: f64,
    dt_ms: f64,
    yaw: f64,
    pitch: f64,
    roll: f64,
    scale: f64,
    inl: f64,
    /// where the camera was heading in this step (az, el degrees from the optical axis), if forward motion was found
    heading: Option<(f32, f32)>,
}

async fn run(video_file: web_sys::File, log_file: Option<web_sys::File>) -> Result<(), JsValue> {
    let fov = FOVS[FOV.with(Cell::get)];
    let step_s = STEPS[STEP.with(Cell::get)];
    out("Loading the video…");
    let v: HtmlVideoElement = el("rv-video");
    v.set_muted(true);
    let url = web_sys::Url::create_object_url_with_blob(&video_file)?;
    let target: web_sys::EventTarget = v.clone().into();
    once(&target, "loadeddata", 20000, || v.set_src(&url)).await?;
    let dur = v.duration();
    if !dur.is_finite() || dur <= 0.0 || v.video_width() == 0 {
        return Err("the browser could not decode this video (HEVC/H.265 does not work in most desktop browsers: use H.264)".into());
    }
    let (vw, vh) = (v.video_width(), v.video_height());
    out("Looking for black bars…");
    let (sx, sy, sw, sh) = find_picture(&v, dur).await?;
    let ww = WORK_W;
    let wh = ((ww as f64 * sh / sw) as u32).max(16) & !1;
    let (_c, ctx) = canvas(ww, wh)?;
    let mut est = Estimator::new();
    let mut steps: Vec<Step> = vec![];
    let (mut tried, mut failed) = (0usize, 0usize);
    let n_total = ((dur - 0.05) / step_s) as usize;
    let started = now();
    for k in 0..=n_total {
        let t = k as f64 * step_s;
        seek(&v, t + 0.001).await?;
        ctx.draw_image_with_html_video_element_and_sw_and_sh_and_dx_and_dy_and_dw_and_dh(
            &v, sx, sy, sw, sh, 0.0, 0.0, ww as f64, wh as f64,
        )?;
        let data = ctx.get_image_data(0.0, 0.0, ww as f64, wh as f64)?.data().0;
        let g = Gray::from_rgba(ww as usize, wh as usize, &data);
        let m = est.push(g, 0.7, fov);
        if k > 0 {
            tried += 1;
            match m {
                Some(m) => steps.push(Step {
                    t_ms: (t - step_s) * 1000.0,
                    dt_ms: step_s * 1000.0,
                    // rotation with forward motion separated out; the plain shift fit only when there are too few points
                    yaw: m
                        .ego
                        .map_or_else(|| yaw_deg(m.dx, ww as usize, fov), |e| e.yaw.to_degrees())
                        as f64,
                    pitch: m.ego.map_or_else(
                        || pitch_deg(m.dy, ww as usize, fov),
                        |e| e.pitch.to_degrees(),
                    ) as f64,
                    roll: m.ego.map_or(m.roll, |e| e.roll).to_degrees() as f64,
                    heading: m.ego.and_then(|e| e.heading),
                    scale: m.scale as f64,
                    inl: m.inliers as f64 / m.tracked.max(1) as f64,
                }),
                None => failed += 1,
            }
        }
        if k % 4 == 0 {
            out(&format!(
                "Analysing {:.1} of {:.1} s … {} steps, {} without an estimate ({:.0} s elapsed)",
                t,
                dur,
                steps.len(),
                failed,
                (now() - started) / 1000.0
            ));
        }
    }
    web_sys::Url::revoke_object_url(&url).ok();

    let mut text = format!(
        "video {vw}x{vh}, {dur:.1} s; picture area {sw:.0}x{sh:.0} (black bars cut); measured on {ww}x{wh}\nstep {:.0} ms, assumed horizontal field of view {fov:.0}° (the true value is unknown; see the compass comparison)\n",
        step_s * 1000.0
    );
    text += &summary(&steps, tried, failed, step_s);

    // compare with the compass
    let mut compass = vec![];
    let mut t0 = 0.0;
    let mut lag = 0.0;
    if let Some(f) = log_file {
        let p = call(f.as_ref(), "text", &[]).map(js_sys::Promise::from);
        let log_text = match p {
            Ok(p) => JsFuture::from(p).await.ok().and_then(|t| t.as_string()),
            Err(_) => None,
        };
        match log_text {
            Some(lt) => {
                let (recs, _) = parse(&lt);
                if let Some(Record::Meta(m)) = recs.first() {
                    t0 = m.start_t;
                }
                compass = bearing_series(&recs);
                let (t, l) = compare(&steps, &compass, t0, fov);
                text += &t;
                lag = l;
            }
            None => text += "\ncould not read the sensor log\n",
        }
    }
    out(&text);
    plot(&steps, &compass, t0 + lag)?;
    Ok(())
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn summary(steps: &[Step], tried: usize, failed: usize, step_s: f64) -> String {
    if steps.is_empty() {
        return format!(
            "no motion could be measured ({tried} frame pairs, {failed} without an estimate)\n"
        );
    }
    let net: f64 = steps.iter().map(|s| s.yaw).sum();
    let path: f64 = steps.iter().map(|s| s.yaw.abs()).sum();
    let fastest = steps
        .iter()
        .map(|s| s.yaw.abs() / step_s)
        .fold(0.0, f64::max);
    let net_p: f64 = steps.iter().map(|s| s.pitch).sum();
    let mut inl: Vec<f64> = steps.iter().map(|s| s.inl).collect();
    let mut sc: Vec<f64> = steps.iter().map(|s| s.scale).collect();
    let mut roll: Vec<f64> = steps.iter().map(|s| s.roll.abs()).collect();
    let mut haz: Vec<f64> = steps
        .iter()
        .filter_map(|s| s.heading.map(|h| h.0 as f64))
        .collect();
    let mut hel: Vec<f64> = steps
        .iter()
        .filter_map(|s| s.heading.map(|h| h.1 as f64))
        .collect();
    let fwd = if haz.is_empty() {
        "forward motion: none found, rotation fitted alone\n".to_string()
    } else {
        format!(
            "forward motion separated from the rotation in {} of {} steps; heading median {:+.0}° right, {:+.0}° up of the optical axis\n",
            haz.len(),
            steps.len(),
            median(&mut haz),
            median(&mut hel)
        )
    };
    format!(
        "{fwd}estimates: {} of {} frame pairs ({} without one: blur, plain walls or too fast)\nmedian share of tracked points that agree: {:.0} %\nyaw from video: net {net:+.0}°, total path {path:.0}°, fastest {fastest:.0} °/s\npitch from video: net {net_p:+.0}°\nroll per step: median {:.2}°; scale per step: median {:.4} (above 1 = moving forward)\n",
        steps.len(),
        tried,
        failed,
        median(&mut inl) * 100.0,
        median(&mut roll),
        median(&mut sc)
    )
}

fn compare(
    steps: &[Step],
    compass: &[birdseye_core::orient::Bearing],
    t0: f64,
    fov: f32,
) -> (String, f64) {
    if compass.len() < 20 {
        return (
            "\nthe sensor log has too few orientation samples to compare\n".into(),
            0.0,
        );
    }
    let video: Vec<(f64, f64, f64)> = steps.iter().map(|s| (s.t_ms, s.dt_ms, s.yaw)).collect();
    match agreement(&video, compass, t0, 1500.0, 40.0) {
        None => (
            "\ncompass comparison: not enough overlapping steps with motion\n".into(),
            0.0,
        ),
        Some(a) => {
            let tan = ((fov as f64).to_radians() / 2.0).tan() * a.slope;
            let fov2 = 2.0 * tan.atan().to_degrees();
            let verdict = if a.r > 0.7 {
                "AGREE: video and compass turn together, so both are usable for yaw"
            } else if a.r > 0.4 {
                "WEAK agreement: one of them is noisy (look at the plot)"
            } else {
                "DO NOT AGREE: at least one of them is not usable here"
            };
            (format!(
                "\ncompass comparison over {} steps:\n  best lag {:+.0} ms (compass clock later than video), correlation r = {:.2} (with no lag {:.2})\n  compass degrees per video degree = {:.2}; field of view that would make them equal: {:.0}° (assumed {fov:.0}°)\n  {verdict}\n",
                a.steps, a.lag_ms, a.r, a.r_at_zero, a.slope, fov2
            ), a.lag_ms)
        }
    }
}

/// Cumulative yaw over time: video (blue) and compass (orange, shifted to start at zero).
fn plot(
    steps: &[Step],
    compass: &[birdseye_core::orient::Bearing],
    t0: f64,
) -> Result<(), JsValue> {
    let c: HtmlCanvasElement = el("rv-plot");
    let ctx: CanvasRenderingContext2d = c.get_context("2d")?.ok_or("no 2d canvas")?.dyn_into()?;
    let (w, h) = (c.width() as f64, c.height() as f64);
    ctx.set_fill_style_str("#151a22");
    ctx.fill_rect(0.0, 0.0, w, h);
    if steps.is_empty() {
        return Ok(());
    }
    let mut cum = vec![(0.0, 0.0)];
    for s in steps {
        let last = cum.last().map_or(0.0, |x| x.1);
        cum.push((s.t_ms + s.dt_ms, last + s.yaw));
    }
    let comp: Vec<(f64, f64)> = if compass.is_empty() {
        vec![]
    } else {
        let base = az_at(compass, t0 + cum[0].0).unwrap_or(0.0);
        cum.iter()
            .filter_map(|(t, _)| az_at(compass, t0 + t).map(|a| (*t, a - base)))
            .collect()
    };
    let tmax = cum.last().map_or(1.0, |x| x.0).max(1.0);
    let (mut lo, mut hi) = (0f64, 0f64);
    for (_, y) in cum.iter().chain(comp.iter()) {
        lo = lo.min(*y);
        hi = hi.max(*y);
    }
    let pad = ((hi - lo) * 0.08).max(5.0);
    let (lo, hi) = (lo - pad, hi + pad);
    let px = |t: f64| 40.0 + t / tmax * (w - 50.0);
    let py = |y: f64| h - 18.0 - (y - lo) / (hi - lo) * (h - 30.0);
    ctx.set_stroke_style_str("#3a4252");
    ctx.begin_path();
    ctx.move_to(40.0, py(0.0));
    ctx.line_to(w - 10.0, py(0.0));
    ctx.stroke();
    let line = |pts: &[(f64, f64)], color: &str| {
        ctx.set_stroke_style_str(color);
        ctx.set_line_width(2.0);
        ctx.begin_path();
        for (i, (t, y)) in pts.iter().enumerate() {
            if i == 0 {
                ctx.move_to(px(*t), py(*y));
            } else {
                ctx.line_to(px(*t), py(*y));
            }
        }
        ctx.stroke();
    };
    line(&cum, "#5b9bff");
    if !comp.is_empty() {
        line(&comp, "#ffa94d");
    }
    ctx.set_fill_style_str("#98a2b3");
    ctx.set_font("12px sans-serif");
    ctx.fill_text(&format!("{hi:.0}°"), 2.0, 14.0)?;
    ctx.fill_text(&format!("{lo:.0}°"), 2.0, h - 6.0)?;
    ctx.fill_text(&format!("{:.0} s", tmax / 1000.0), w - 40.0, h - 4.0)?;
    ctx.set_fill_style_str("#5b9bff");
    ctx.fill_text("video yaw", 50.0, 14.0)?;
    if !comp.is_empty() {
        ctx.set_fill_style_str("#ffa94d");
        ctx.fill_text("compass bearing", 120.0, 14.0)?;
    }
    Ok(())
}
