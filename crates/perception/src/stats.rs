//! Statistics shown in the About pane: durations, run times, memory, GPS, device.

use crate::*;

#[derive(Default, Clone, Copy)]
pub struct Series {
    n: u32,
    sum: f64,
    min: f64,
    max: f64,
    last: f64,
}

impl Series {
    pub fn add(&mut self, v: f64) {
        if self.n == 0 {
            self.min = v;
            self.max = v;
        } else {
            self.min = self.min.min(v);
            self.max = self.max.max(v);
        }
        self.n += 1;
        self.sum += v;
        self.last = v;
    }
    fn mean(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum / self.n as f64
        }
    }
    fn text(&self) -> String {
        if self.n == 0 {
            return "not run yet".into();
        }
        format!(
            "{} runs · last {:.0} ms · mean {:.0} · min {:.0} · max {:.0}",
            self.n,
            self.last,
            self.mean(),
            self.min,
            self.max
        )
    }
}

#[derive(Default)]
pub struct Stats {
    pub depth: Series,
    pub seg: Series,
    pub frame: Series,
    pub depth_load: String,
    pub seg_load: String,
    pub seg_build_ms: f64,
    pub camera: String,
    pub live_total_ms: f64,
    pub live_since: Option<f64>,
    pub gps_fixes: u32,
    pub gps_with_speed: u32,
    pub gps_acc: f64,
    pub top_speed: f64,
}

thread_local! {
    static STATS: RefCell<Stats> = RefCell::new(Stats::default());
}

pub fn with<R>(f: impl FnOnce(&mut Stats) -> R) -> R {
    STATS.with(|s| f(&mut s.borrow_mut()))
}

pub fn reset() {
    with(|s| {
        let live = s.live_since.map(|_| now());
        *s = Stats::default();
        s.live_since = live;
    });
    refresh();
}

fn clock(ms: f64) -> String {
    let t = (ms / 1000.0) as u64;
    if t >= 3600 {
        format!("{}:{:02}:{:02}", t / 3600, t / 60 % 60, t % 60)
    } else {
        format!("{}:{:02}", t / 60, t % 60)
    }
}

fn mb(bytes: f64) -> String {
    format!("{:.0} MB", bytes / 1e6)
}

fn rows() -> Vec<(&'static str, String)> {
    let nav: JsValue = win().navigator().into();
    let s = with(|s| {
        (
            s.depth,
            s.seg,
            s.frame,
            s.depth_load.clone(),
            s.seg_load.clone(),
            s.seg_build_ms,
            s.camera.clone(),
            s.live_total_ms + s.live_since.map_or(0.0, |t| now() - t),
            s.gps_fixes,
            s.gps_with_speed,
            s.gps_acc,
            s.top_speed,
        )
    });
    let (depth, seg, frame, dload, sload, sbuild, camera, live_ms, fixes, with_speed, acc, top) = s;
    let mut r: Vec<(&'static str, String)> = vec![];
    r.push(("Page open", clock(now())));
    r.push((
        "Camera",
        format!(
            "{} · live for {}{}",
            if LIVE.with(Cell::get) { "on" } else { "off" },
            clock(live_ms),
            if camera.is_empty() {
                String::new()
            } else {
                format!(" · {camera}")
            }
        ),
    ));
    r.push((
        "Whole frame",
        if frame.n == 0 {
            "no live frames yet".into()
        } else {
            format!(
                "{} · {:.2} frames/s on average",
                frame.text(),
                1000.0 / frame.mean()
            )
        },
    ));
    let tier = LOADED.with(|l| l.borrow().as_ref().map(|x| DEPTH_TIERS[x.tier].0));
    r.push((
        "Depth",
        format!(
            "{}\n{}\n{}",
            tier.unwrap_or("network not loaded"),
            depth.text(),
            if dload.is_empty() {
                "load: –".to_string()
            } else {
                format!("load: {dload}")
            }
        ),
    ));
    r.push((
        "Segmentation",
        format!(
            "{}\n{}\n{}",
            seg::tier_name(),
            seg.text(),
            if sload.is_empty() {
                "load: –".to_string()
            } else {
                format!(
                    "load: {sload}{}",
                    if sbuild > 0.0 {
                        format!(" · network build {sbuild:.0} ms")
                    } else {
                        String::new()
                    }
                )
            }
        ),
    ));
    r.push(("Where the networks run", crate::placement_text()));
    r.push(("Where the Render view draws", crate::render::places_text()));
    r.push(("Motion (experimental)", crate::motion::text()));
    r.push((
        "GPS",
        if fixes == 0 {
            "no fix yet".into()
        } else {
            format!("{fixes} fixes ({with_speed} with speed) · last accuracy ±{acc:.0} m · top speed {:.0} km/h", top * 3.6)
        },
    ));
    let wasm = get(&get(&wasm_bindgen::memory(), "buffer"), "byteLength").as_f64();
    let heap = get(
        &get(
            &win().performance().map_or(JsValue::UNDEFINED, Into::into),
            "memory",
        ),
        "usedJSHeapSize",
    )
    .as_f64();
    r.push((
        "Memory",
        format!(
            "Rust/wasm {}{}",
            wasm.map_or("–".into(), mb),
            heap.map_or(String::new(), |h| format!(" · JavaScript heap {}", mb(h)))
        ),
    ));
    let cores = get(&nav, "hardwareConcurrency").as_f64();
    let dev_mem = get(&nav, "deviceMemory").as_f64();
    let w = win();
    r.push((
        "Device",
        format!(
            "{} cores{} · {} compute thread(s) · screen {}×{} at {:.1}×",
            cores.map_or("?".into(), |c| format!("{c:.0}")),
            dev_mem.map_or(String::new(), |m| format!(" · about {m:.0} GB memory")),
            crate::cpu_worker::threads(),
            w.inner_width().ok().and_then(|v| v.as_f64()).unwrap_or(0.0),
            w.inner_height()
                .ok()
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0),
            w.device_pixel_ratio()
        ),
    ));
    r
}

/// One fact per line, one paragraph per part: " | " separates the parts of a row, " · " the facts inside a part.
fn spaced(v: &str) -> String {
    v.replace(" | ", "\n\n").replace(" · ", "\n")
}

/// Rewrites the statistics list when the settings dialog is open.
pub fn refresh() {
    let open = doc()
        .get_element_by_id("settings")
        .is_some_and(|e| e.class_list().contains("show"));
    if !open {
        return;
    }
    let mut html = String::new();
    for (k, v) in rows() {
        // all values are numbers and fixed words made here, never page or user text
        html += &format!("<dt>{k}</dt><dd>{}</dd>", spaced(&v).replace('\n', "<br>"));
    }
    el::<web_sys::Element>("stats").set_inner_html(&html);
}

/// The statistics as plain text, for the copy button.
pub fn text() -> String {
    rows()
        .iter()
        .map(|(k, v)| format!("{k}\n{}", spaced(v)))
        .collect::<Vec<_>>()
        .join("\n\n")
}
