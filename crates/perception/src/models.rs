//! The network files and the person: a file the page does not have yet is never fetched behind the user's back. A dialog asks, and the
//! user chooses between "Download and save to file" (the file also goes to the disk, so the next time it can be loaded from there),
//! "Load from file…" (a copy saved earlier; its sha256 must be the one the server publishes) and the X (cancel). A cancel is an
//! error with the text "cancelled:<name>"; for a network that is not the default one the caller then puts the settings back to the default.
use crate::{call, err_text, get, set_class, win};
use js_sys::{Array, Object, Reflect};
use std::cell::RefCell;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

/// The error text of a cancelled dialog: "cancelled:" and the file name.
const CANCELLED: &str = "cancelled:";

thread_local! {
    /// resolves the promise the open dialog waits on, with `[kind, payload]`
    static WAIT: RefCell<Option<js_sys::Function>> = const { RefCell::new(None) };
    /// the file name the open dialog is about
    static NAME: RefCell<String> = const { RefCell::new(String::new()) };
    /// what a download that broke off has already got: (url, bytes). The next Download of the same file continues there (`Range`), in this
    /// page only (it is not written anywhere); a cancel with the X drops it.
    static PARTIAL: RefCell<Option<(String, Vec<u8>)>> = const { RefCell::new(None) };
    /// the running download, so that the X can stop it
    static ABORT: RefCell<Option<JsValue>> = const { RefCell::new(None) };
}

/// The file name when `e` is a cancelled dialog.
pub(crate) fn cancelled(e: &JsValue) -> Option<String> {
    e.as_string()?.strip_prefix(CANCELLED).map(str::to_string)
}

fn text(id: &str, t: &str) {
    if let Some(e) = crate::doc().get_element_by_id(id) {
        e.set_text_content(Some(t));
    }
}

fn show(on: bool) {
    for id in ["mbackdrop", "model-dlg"] {
        if let Some(e) = crate::doc()
            .get_element_by_id(id)
            .and_then(|e| e.dyn_into::<web_sys::HtmlElement>().ok())
        {
            let _ = e
                .style()
                .set_property("display", if on { "block" } else { "none" });
        }
    }
    set_class("model-dlg", "show", on);
}

fn message(t: &str, bad: bool) {
    set_class("md-msg", "d-none", t.is_empty());
    set_class("md-msg", "text-danger", bad);
    text("md-msg", t);
}

fn resolve(kind: &str, payload: JsValue) {
    if let Some(f) = WAIT.with(|w| w.borrow_mut().take()) {
        let _ = f.call1(&JsValue::NULL, &Array::of2(&kind.into(), &payload));
    }
}

/// Connects the dialog's buttons (called once at start).
pub(crate) fn wire() {
    let click = |id: &str, f: Box<dyn FnMut()>| {
        let c = Closure::<dyn FnMut()>::new(f);
        if let Some(e) = crate::doc()
            .get_element_by_id(id)
            .and_then(|e| e.dyn_into::<web_sys::HtmlElement>().ok())
        {
            e.set_onclick(Some(c.as_ref().unchecked_ref()));
        }
        c.forget();
    };
    click(
        "md-close",
        Box::new(|| {
            // a running download is stopped by the X; a waiting dialog is closed by it
            if let Some(a) = ABORT.with(|a| a.borrow().clone()) {
                let _ = call(&a, "abort", &[]);
            }
            resolve("cancel", JsValue::NULL)
        }),
    );
    // the automatic way: download and keep in this browser, no file is written
    click("md-auto", Box::new(|| resolve("auto", JsValue::NULL)));
    click(
        "mbackdrop",
        Box::new(|| {
            if let Some(a) = ABORT.with(|a| a.borrow().clone()) {
                let _ = call(&a, "abort", &[]);
            }
            resolve("cancel", JsValue::NULL)
        }),
    );
    click(
        "md-file",
        Box::new(|| {
            if let Some(i) = crate::doc()
                .get_element_by_id("md-input")
                .and_then(|e| e.dyn_into::<web_sys::HtmlElement>().ok())
            {
                i.click();
            }
        }),
    );
    // the save picker must be asked inside the click itself (a page may only ask for it while the click is fresh)
    click(
        "md-save",
        Box::new(|| {
            let picker = get(&win().into(), "showSaveFilePicker");
            let handle = if picker.is_function() {
                let o = Object::new();
                let _ = Reflect::set(
                    &o,
                    &"suggestedName".into(),
                    &NAME.with(|n| n.borrow().clone()).into(),
                );
                match call(&win().into(), "showSaveFilePicker", &[o.into()]) {
                    Ok(p) => p,
                    Err(e) => {
                        message(&format!("The save dialog failed: {}", err_text(&e)), true);
                        return;
                    }
                }
            } else {
                JsValue::NULL
            };
            resolve("save", handle);
        }),
    );
    let input: web_sys::HtmlInputElement = crate::el("md-input");
    let c = Closure::<dyn FnMut()>::new(|| {
        let i: web_sys::HtmlInputElement = crate::el("md-input");
        if let Some(f) = i.files().and_then(|f| f.get(0)) {
            resolve("file", f.into());
        }
        i.set_value(""); // the same file can be chosen again
    });
    input.set_onchange(Some(c.as_ref().unchecked_ref()));
    c.forget();
}

/// SHA-256 of `bytes` as hex, computed here over the bytes where they are (`birdseye_core::sha256`): the browser's `crypto.subtle.digest`
/// needs a full second copy of the input, which for a 390 MB network is what filled the tab's memory. The work is cut into 8 MB steps with
/// a pause between them, so the page stays alive while it runs.
pub(crate) async fn sha256_hex(bytes: &[u8]) -> Result<String, JsValue> {
    let mut h = birdseye_core::sha256::Sha256::new();
    for piece in bytes.chunks(8 << 20) {
        h.update(piece);
        crate::sleep(0).await;
    }
    Ok(h.finish_hex())
}

/// The bytes of a file the user chose (or any Blob), read piece by piece into one buffer of the right size: `arrayBuffer()` would hold
/// the whole file in JavaScript memory next to the copy in the page.
pub(crate) async fn read_blob(blob: &JsValue) -> Result<Vec<u8>, JsValue> {
    let mut buf = Vec::with_capacity(get(blob, "size").as_f64().unwrap_or(0.0) as usize);
    let reader = call(&call(blob, "stream", &[])?, "getReader", &[])?;
    loop {
        let p: js_sys::Promise = call(&reader, "read", &[])?.dyn_into()?;
        let chunk = JsFuture::from(p).await?;
        if get(&chunk, "done").as_bool().unwrap_or(true) {
            return Ok(buf);
        }
        let piece = js_sys::Uint8Array::new(&get(&chunk, "value"));
        let at = buf.len();
        buf.resize(at + piece.length() as usize, 0);
        piece.copy_to(&mut buf[at..]);
    }
}

/// SHA-256 of a File (or any Blob) as hex, read through its stream and hashed piece by piece: the file is never held in memory, so a
/// network of a gigabyte can be checked and sent.
pub(crate) async fn sha256_blob(blob: &JsValue) -> Result<String, JsValue> {
    let reader = call(&call(blob, "stream", &[])?, "getReader", &[])?;
    let mut h = birdseye_core::sha256::Sha256::new();
    loop {
        let p: js_sys::Promise = call(&reader, "read", &[])?.dyn_into()?;
        let chunk = JsFuture::from(p).await?;
        if get(&chunk, "done").as_bool().unwrap_or(true) {
            return Ok(h.finish_hex());
        }
        let piece = js_sys::Uint8Array::new(&get(&chunk, "value")).to_vec();
        h.update(&piece);
        crate::sleep(0).await;
    }
}

/// The size of the file at the server in bytes, when the server says: a request for the first byte only, whose answer carries the total in
/// `content-range` (a plain HEAD does not survive the redirects of a file host).
pub(crate) async fn size_bytes(url: &str) -> Option<f64> {
    let o = Object::new();
    let h = Object::new();
    Reflect::set(&h, &"range".into(), &"bytes=0-0".into()).ok()?;
    Reflect::set(&o, &"headers".into(), &h).ok()?;
    let p: js_sys::Promise = call(&win().into(), "fetch", &[url.into(), o.into()])
        .ok()?
        .dyn_into()
        .ok()?;
    let r: web_sys::Response = JsFuture::from(p).await.ok()?.dyn_into().ok()?;
    let total = call(
        &get(r.as_ref(), "headers"),
        "get",
        &["content-range".into()],
    )
    .ok()?
    .as_string()?;
    total.rsplit('/').next()?.parse::<f64>().ok()
}

fn mb(b: f64) -> String {
    if b >= 100e6 {
        format!("{:.0} MB", b / 1e6)
    } else {
        format!("{:.1} MB", b / 1e6)
    }
}

fn duration(s: f64) -> String {
    if s < 90.0 {
        format!("{:.0} s", s.max(1.0))
    } else if s < 5400.0 {
        format!("{:.0} min {:.0} s", (s / 60.0).floor(), s % 60.0)
    } else {
        format!("{:.1} h", s / 3600.0)
    }
}

/// The progress bar and its text under the dialog's message (`total` in bytes when known).
fn progress(done: f64, total: Option<f64>, speed: Option<f64>) {
    set_class("md-prog", "d-none", false);
    let mut t = format!("{} downloaded", mb(done));
    let mut width = 100.0;
    if let Some(total) = total.filter(|t| *t > 0.0) {
        width = (done / total * 100.0).clamp(0.0, 100.0);
        t = format!("{} of {} · {:.0} %", mb(done), mb(total), width.floor());
        if let Some(sp) = speed.filter(|s| *s > 0.0) {
            t.push_str(&format!(
                " · {}/s · about {} left",
                mb(sp),
                duration((total - done).max(0.0) / sp)
            ));
        }
    } else if let Some(sp) = speed.filter(|s| *s > 0.0) {
        t.push_str(&format!(" · {}/s", mb(sp)));
    }
    if let Some(b) = crate::doc()
        .get_element_by_id("md-bar")
        .and_then(|e| e.dyn_into::<web_sys::HtmlElement>().ok())
    {
        let _ = b.style().set_property("width", &format!("{width:.1}%"));
        let _ = b.set_attribute("aria-valuenow", &format!("{width:.0}"));
        b.set_class_name(if total.is_some() {
            "progress-bar"
        } else {
            "progress-bar progress-bar-striped progress-bar-animated"
        });
    }
    text("md-prog-t", &t);
}

/// The three ways of getting the file are switched off while one of them runs (the X stays).
fn buttons(on: bool) {
    for id in ["md-auto", "md-save", "md-file"] {
        if let Some(b) = crate::doc().get_element_by_id(id) {
            if on {
                let _ = b.remove_attribute("disabled");
            } else {
                let _ = b.set_attribute("disabled", "");
            }
        }
    }
}

/// A failed request or read during a download, in words (the dialog's own button continues it; nothing is tried behind the user's back).
fn lost(url: &str, e: &JsValue) -> JsValue {
    let host = url.split('/').nth(2).unwrap_or("the server");
    JsValue::from_str(&format!("No connection to {host} ({})", err_text(e)))
}

/// Downloads `url` with a progress bar. `total` is the size the server named earlier. A broken connection keeps what has arrived
/// (`PARTIAL`): the next call for the same file asks the server for the rest with a `Range` request, and the sha256 check at the end
/// (done by the caller) decides whether the pieces make the file. An error says how far it got.
async fn download(url: &str, total_hint: Option<f64>) -> Result<Vec<u8>, JsValue> {
    let (mut buf, resumed) = match PARTIAL.with(|p| p.borrow_mut().take()) {
        Some((u, b)) if u == url && !b.is_empty() => {
            let n = b.len();
            (b, n)
        }
        _ => (Vec::new(), 0),
    };
    let controller = Reflect::construct(
        &get(&win().into(), "AbortController").unchecked_into::<js_sys::Function>(),
        &Array::new(),
    )?;
    ABORT.with(|a| *a.borrow_mut() = Some(controller.clone()));
    let result = download_inner(url, total_hint, &mut buf, resumed, &controller).await;
    ABORT.with(|a| *a.borrow_mut() = None);
    match result {
        Ok(()) => Ok(buf),
        Err(e) => {
            let aborted = get(&get(&controller, "signal"), "aborted")
                .as_bool()
                .unwrap_or(false);
            if aborted {
                // the user pressed the X: nothing is kept
                return Err(JsValue::from_str(&format!("{CANCELLED}{url}")));
            }
            let got = buf.len();
            if got > 0 {
                PARTIAL.with(|p| *p.borrow_mut() = Some((url.to_string(), buf)));
            }
            Err(JsValue::from_str(&format!(
                "{} (the download stopped after {}{}: Download continues from there)",
                err_text(&e),
                mb(got as f64),
                total_hint
                    .map(|t| format!(" of {}", mb(t)))
                    .unwrap_or_default()
            )))
        }
    }
}

async fn download_inner(
    url: &str,
    total_hint: Option<f64>,
    buf: &mut Vec<u8>,
    resumed: usize,
    controller: &JsValue,
) -> Result<(), JsValue> {
    let init = Object::new();
    Reflect::set(&init, &"signal".into(), &get(controller, "signal"))?;
    if resumed > 0 {
        let h = Object::new();
        Reflect::set(&h, &"range".into(), &format!("bytes={resumed}-").into())?;
        Reflect::set(&init, &"headers".into(), &h)?;
    }
    progress(buf.len() as f64, total_hint, None);
    let p: js_sys::Promise =
        call(&win().into(), "fetch", &[url.into(), init.into()])?.dyn_into()?;
    let r: web_sys::Response = JsFuture::from(p)
        .await
        .map_err(|e| lost(url, &e))?
        .dyn_into()?;
    if !r.ok() {
        return Err(format!("{url}: HTTP {}", r.status()).into());
    }
    if resumed > 0 && r.status() != 206 {
        // the server sent the whole file again: start over, say so (never glue a whole file behind a part)
        buf.clear();
        text(
            "md-prog-t",
            "The server cannot continue a download: starting again from the beginning.",
        );
    } else if resumed > 0 {
        let cr = call(
            &get(r.as_ref(), "headers"),
            "get",
            &["content-range".into()],
        )?
        .as_string()
        .unwrap_or_default();
        if !cr.starts_with(&format!("bytes {resumed}-")) {
            buf.clear();
            return Err(format!("the server answered the continuation with '{cr}' instead of the bytes from {resumed}: the part is dropped, press Download again").into());
        }
    }
    let total = total_hint.or_else(|| {
        let n = call(
            &get(r.as_ref(), "headers"),
            "get",
            &["content-length".into()],
        )
        .ok()?
        .as_string()?
        .parse::<f64>()
        .ok()?;
        Some(n + buf.len() as f64)
    });
    if let Some(t) = total {
        buf.reserve((t as usize).saturating_sub(buf.len()));
    }
    let body = get(r.as_ref(), "body");
    if body.is_null() || body.is_undefined() {
        return Err("the answer has no body".into());
    }
    let reader = call(&body, "getReader", &[])?;
    let (start, from) = (crate::now(), buf.len());
    let mut last = 0.0;
    loop {
        let p: js_sys::Promise = call(&reader, "read", &[])?.dyn_into()?;
        let chunk = JsFuture::from(p).await.map_err(|e| lost(url, &e))?;
        if get(&chunk, "done").as_bool().unwrap_or(true) {
            break;
        }
        buf.extend_from_slice(&js_sys::Uint8Array::new(&get(&chunk, "value")).to_vec());
        let t = crate::now();
        if t - last >= 150.0 {
            last = t;
            let secs = ((t - start) / 1000.0).max(0.25);
            progress(
                buf.len() as f64,
                total,
                Some((buf.len() - from) as f64 / secs),
            );
        }
    }
    if let Some(t) = total {
        if (buf.len() as f64) < t {
            return Err(format!(
                "the connection ended early: {} of {}",
                mb(buf.len() as f64),
                mb(t)
            )
            .into());
        }
    }
    progress(buf.len() as f64, total, None);
    Ok(())
}

/// "huggingface.co" for a file at its original source, "this server" for one stored next to the page.
fn host_of(url: &str) -> String {
    match url
        .strip_prefix("https://")
        .and_then(|r| r.split('/').next())
    {
        Some(h) => h.to_string(),
        None => "this server".to_string(),
    }
}

/// Writes the bytes to a file the user chose (`handle`, from the save picker) or, where the browser has no picker (Android), as a download.
async fn write_file(handle: &JsValue, name: &str, bytes: &[u8]) -> Result<(), JsValue> {
    // 4 MB pieces: one whole copy of the file in JavaScript memory next to the one in the page is what filled the tab
    if !handle.is_null() && !handle.is_undefined() {
        let p: js_sys::Promise = call(handle, "createWritable", &[])?.dyn_into()?;
        let w = JsFuture::from(p).await?;
        for piece in bytes.chunks(4 << 20) {
            let p: js_sys::Promise =
                call(&w, "write", &[js_sys::Uint8Array::from(piece).into()])?.dyn_into()?;
            JsFuture::from(p).await?;
        }
        let p: js_sys::Promise = call(&w, "close", &[])?.dyn_into()?;
        JsFuture::from(p).await?;
        return Ok(());
    }
    // no file picker (Android): a Blob made of 4 MB pieces (the browser may keep a big Blob on disk)
    let parts = Array::new();
    for piece in bytes.chunks(4 << 20) {
        parts.push(&js_sys::Uint8Array::from(piece));
    }
    let blob = Reflect::construct(
        &get(&win().into(), "Blob").unchecked_into::<js_sys::Function>(),
        &Array::of1(&parts),
    )?;
    let url = call(&get(&win().into(), "URL"), "createObjectURL", &[blob])?
        .as_string()
        .ok_or("no object URL")?;
    let a: web_sys::HtmlElement = crate::doc().create_element("a")?.dyn_into()?;
    a.set_attribute("href", &url)?;
    a.set_attribute("download", name)?;
    a.click();
    let u2 = url.clone();
    let c = Closure::once_into_js(move || {
        let _ = call(&get(&win().into(), "URL"), "revokeObjectURL", &[u2.into()]);
    });
    let _ = win().set_timeout_with_callback_and_timeout_and_arguments_0(c.unchecked_ref(), 60_000);
    Ok(())
}

/// Asks the user how the file `name` (published at `url` with this `want` sha256) comes to the page. Returns its bytes, or the error
/// "cancelled:<name>" when the user closes the dialog.
pub(crate) async fn ask(name: &str, url: &str, want: &str) -> Result<Vec<u8>, JsValue> {
    NAME.with(|n| *n.borrow_mut() = name.to_string());
    let size = size_bytes(url).await;
    text("md-title", name);
    text(
        "md-text",
        &format!(
            "Not in this browser yet{} · {}",
            size.map(|s| format!(" ({})", mb(s))).unwrap_or_default(),
            host_of(url)
        ),
    );
    message("", false);
    set_class("md-prog", "d-none", true);
    buttons(true);
    let part = PARTIAL.with(|p| {
        p.borrow()
            .as_ref()
            .filter(|(u, _)| u == url)
            .map(|(_, b)| b.len())
    });
    text(
        "md-auto-t",
        &match part {
            Some(n) => format!("Continue the download (from {})", mb(n as f64)),
            None => "Download".to_string(),
        },
    );
    show(true);
    let result = loop {
        let p = js_sys::Promise::new(&mut |res, _| WAIT.with(|w| *w.borrow_mut() = Some(res)));
        let ev: Array = JsFuture::from(p).await?.dyn_into()?;
        let (kind, payload) = (ev.get(0).as_string().unwrap_or_default(), ev.get(1));
        match kind.as_str() {
            "file" => {
                message("Reading the file…", false);
                let bytes = read_blob(&payload).await?;
                let sha = sha256_hex(&bytes).await?;
                if sha == want {
                    break Ok(bytes);
                }
                message(
                    &format!(
                        "Wrong file for {name} (sha256 {}, expected {})",
                        &sha[..12],
                        &want[..12]
                    ),
                    true,
                );
            }
            "save" | "auto" => {
                let auto = kind == "auto";
                let handle = if payload.is_null() {
                    JsValue::NULL
                } else {
                    match JsFuture::from(payload.dyn_into::<js_sys::Promise>()?).await {
                        Ok(h) => h,
                        Err(e) if get(&e, "name").as_string().as_deref() == Some("AbortError") => {
                            message("Nothing was saved: choose where to save, or cancel.", false);
                            continue;
                        }
                        Err(e) => {
                            message(&format!("The save dialog failed: {}", err_text(&e)), true);
                            continue;
                        }
                    }
                };
                message("", false);
                buttons(false);
                let got = download(url, size).await;
                buttons(true);
                let bytes = match got {
                    Ok(b) => b,
                    Err(e) => {
                        if cancelled(&e).is_some() {
                            break Err(JsValue::from_str(&format!("{CANCELLED}{name}")));
                        }
                        let n = PARTIAL.with(|p| p.borrow().as_ref().map(|(_, b)| b.len()));
                        text(
                            "md-auto-t",
                            &match n {
                                Some(n) => format!("Continue the download (from {})", mb(n as f64)),
                                None => "Download".to_string(),
                            },
                        );
                        message(&format!("The download failed: {}", err_text(&e)), true);
                        continue;
                    }
                };
                text("md-prog-t", "Checking the file…");
                let sha = sha256_hex(&bytes).await?;
                if sha != want {
                    message(
                        &format!(
                            "Wrong file for {name} (sha256 {}, expected {})",
                            &sha[..12],
                            &want[..12]
                        ),
                        true,
                    );
                    continue;
                }
                if auto {
                    break Ok(bytes);
                }
                if let Err(e) = write_file(&handle, name, &bytes).await {
                    message(
                        &format!("The file could not be written: {}", err_text(&e)),
                        true,
                    );
                    continue;
                }
                break Ok(bytes);
            }
            _ => break Err(JsValue::from_str(&format!("{CANCELLED}{name}"))),
        }
    };
    show(false);
    result
}
