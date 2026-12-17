//! The app starts with the smallest networks. Once they are loaded the page times one pass of each on this machine, in the background,
//! and offers a bigger size (a pop-up) only when the time predicted for it is near real time (`OFFER_MS`). The prediction is the measured
//! time x the ratio of the work (`birdseye_core::sched::offer_size`, unit tested). "Not now" is remembered for that size; the sizes can
//! still be chosen freely in Development. Accepting changes the setting, which loads the network (and asks for the file if it is missing).
use crate::*;
use std::cell::{Cell, RefCell};

/// A pass must be predicted to take at most this long: about two pictures a second, what a ride can follow. (A test build can set
/// `FSD_OFFER_MS` at compile time to see the pop-up on a slower machine; the shipped build never does.)
fn offer_ms() -> f64 {
    option_env!("FSD_OFFER_MS")
        .and_then(|s| s.parse().ok())
        .unwrap_or(500.0)
}
/// Work of one pass, GMAC, by size: depth 196 / 266 / 518 Small / 518 Base, segmentation 192x384 / 384x768 (counted by `nn_run`;
/// Base is the Small figure x 3.66, the ratio measured at 266 px).
const DEPTH_GMAC: [f64; 4] = [6.19, 11.96, 58.0, 212.0];
const SEG_GMAC: [f64; 2] = [2.05, 9.9];

thread_local! {
    static ASKED: Cell<bool> = const { Cell::new(false) };
    static WAIT: RefCell<Option<js_sys::Function>> = const { RefCell::new(None) };
}

fn declined_list() -> Vec<String> {
    settings::get("offers-no")
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

fn declined(tag: &str) -> bool {
    declined_list().iter().any(|t| t == tag)
}

/// Remembers that the user does not want this size offered again.
pub(crate) fn decline(tag: &str) {
    let mut l = declined_list();
    if !l.iter().any(|t| t == tag) {
        l.push(tag.to_string());
        settings::set("offers-no", &l.join(" "));
    }
}

fn answer(yes: bool) {
    if let Some(f) = WAIT.with(|w| w.borrow_mut().take()) {
        let _ = f.call1(&JsValue::NULL, &JsValue::from_bool(yes));
    }
}

fn show(on: bool) {
    for id in ["obackdrop", "offer-dlg"] {
        if let Some(e) = doc()
            .get_element_by_id(id)
            .and_then(|e| e.dyn_into::<web_sys::HtmlElement>().ok())
        {
            let _ = e
                .style()
                .set_property("display", if on { "block" } else { "none" });
        }
    }
    set_class("offer-dlg", "show", on);
}

/// Connects the pop-up's buttons (called once at start).
pub(crate) fn wire() {
    for (id, yes) in [
        ("of-yes", true),
        ("of-no", false),
        ("of-close", false),
        ("obackdrop", false),
    ] {
        let c = Closure::<dyn FnMut()>::new(move || answer(yes));
        if let Some(e) = doc()
            .get_element_by_id(id)
            .and_then(|e| e.dyn_into::<web_sys::HtmlElement>().ok())
        {
            e.set_onclick(Some(c.as_ref().unchecked_ref()));
        }
        c.forget();
    }
}

async fn ask(title: &str, text: &str, yes: &str) -> bool {
    set_text("of-title", title);
    set_text("of-text", text);
    set_text("of-yes-t", yes);
    show(true);
    let p = js_sys::Promise::new(&mut |resolve, _| WAIT.with(|w| *w.borrow_mut() = Some(resolve)));
    let r = wasm_bindgen_futures::JsFuture::from(p).await;
    show(false);
    r.ok().and_then(|v| v.as_bool()).unwrap_or(false)
}

/// Adds a line to the latest-message box (Development shows it) without touching the status line.
fn note(line: &str) {
    let e = el::<web_sys::HtmlElement>("pc-out");
    let old = e.text_content().unwrap_or_default();
    e.set_text_content(Some(&format!("{old}\n{line}")));
}

fn set_text(id: &str, t: &str) {
    if let Some(e) = doc().get_element_by_id(id) {
        e.set_text_content(Some(t));
    }
}

/// Starts the check after the networks are loaded: once per page, with the pop-up. In development mode (the sizes are chosen by hand) it
/// only times the passes and writes the predictions into the latest message, every time a network has loaded.
pub(crate) fn schedule() {
    // the speed test would send made-up pictures to the server, and what it measures is the server's speed: no offer there
    if crate::remote::wanted() {
        return;
    }
    let dev = settings::on("dev");
    if !dev && ASKED.with(|a| a.replace(true)) {
        return;
    }
    wasm_bindgen_futures::spawn_local(async move {
        if let Err(e) = run(dev).await {
            status(&format!("Speed test failed: {}", err_text(&e)), true);
        }
    });
}

async fn run(log_only: bool) -> Result<(), JsValue> {
    // a moment for the page to settle after the load: the test must not be the first thing the user sees move
    sleep(3000).await;
    // depth
    let cur = settings::index("depthsize");
    // the Large size (index 4) is a choice for the server, never offered
    let net = crate::loaded_net().filter(|_| cur < DEPTH_GMAC.len());
    if let Some(net) = net {
        let ms = net.bench_ms().await?;
        note(&format!(
            "Speed test: one {} depth pass takes {ms:.0} ms on this machine.",
            depth_name(cur)
        ));
        if log_only {
            let p = |i: usize| ms * DEPTH_GMAC[i] / DEPTH_GMAC[cur];
            note(&format!(
                "Predicted from that: 266 px {:.0} ms, 518 px {:.0} ms, 518 px Base {:.0} ms.",
                p(1),
                p(2),
                p(3)
            ));
        } else if let Some((i, pred)) =
            birdseye_core::sched::offer_size(&DEPTH_GMAC, cur, ms, offer_ms(), &|i| {
                declined(&format!("d{i}"))
            })
        {
            let base = i == 3;
            let text = format!(
                "This device runs the {} depth network at {ms:.0} ms per picture. The {} network should take about {pred:.0} ms (predicted from the work, not measured) and draws sharper surfaces.{}",
                depth_name(cur),
                depth_name(i),
                if base {
                    " Its weights are 390 MB to download (from Hugging Face, once) and licensed CC-BY-NC: not for commercial use."
                } else {
                    ""
                }
            );
            if ask(
                &format!("Use the {} depth network?", depth_name(i)),
                &text,
                "Use it",
            )
            .await
            {
                settings::set("depthsize", &i.to_string());
                sync_groups();
                apply("depthsize");
                // the new network loads (and asks for its file when it is missing); the segmentation offer comes after it
                while PRELOADING.with(Cell::get) {
                    sleep(200).await;
                }
            } else {
                decline(&format!("d{i}"));
            }
        }
    }
    // segmentation
    let cur = settings::index("segsize");
    if let Some(ms) = seg::bench_ms().await? {
        note(&format!(
            "Speed test: one segmentation pass takes {ms:.0} ms on this machine."
        ));
        if log_only {
            note(&format!(
                "Predicted from that: 384×768 {:.0} ms.",
                ms * SEG_GMAC[1] / SEG_GMAC[cur]
            ));
        } else if let Some((i, pred)) =
            birdseye_core::sched::offer_size(&SEG_GMAC, cur, ms, offer_ms(), &|i| {
                declined(&format!("s{i}"))
            })
        {
            let text = format!(
                "This device runs the 192×384 segmentation network at {ms:.0} ms per picture. The 384×768 network should take about {pred:.0} ms (predicted) and finds people, bikes and signs the small one misses."
            );
            if ask("Use the larger segmentation network?", &text, "Use it").await {
                settings::set("segsize", &i.to_string());
                sync_groups();
                apply("segsize");
            } else {
                decline(&format!("s{i}"));
            }
        }
    }
    Ok(())
}

fn depth_name(i: usize) -> &'static str {
    ["196 px", "266 px", "518 px", "518 px Base"][i.min(3)]
}
