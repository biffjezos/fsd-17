//! The network files and the person: a file the page does not have yet is never fetched behind the user's back. A dialog asks, and the
//! user chooses between "Download and save to file" (the file also goes to the disk, so the next time it can be loaded from there),
//! "Load from file…" (a copy saved earlier; its sha256 must be the one the server publishes) and the X (cancel). A cancel is an
//! error with the text "cancelled:<name>"; for a network that is not the default one the caller then puts the settings back to the default.
use crate::{call, err_text, fetch_bytes, get, set_class, win};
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
    click("md-close", Box::new(|| resolve("cancel", JsValue::NULL)));
    // the automatic way: download and keep in this browser, no file is written
    click("md-auto", Box::new(|| resolve("auto", JsValue::NULL)));
    click("mbackdrop", Box::new(|| resolve("cancel", JsValue::NULL)));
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

pub(crate) async fn sha256_hex(bytes: &[u8]) -> Result<String, JsValue> {
    let subtle = get(&get(&win().into(), "crypto"), "subtle");
    if subtle.is_undefined() {
        return Err("this page has no crypto.subtle (it needs a secure page)".into());
    }
    let p: js_sys::Promise = call(
        &subtle,
        "digest",
        &["SHA-256".into(), js_sys::Uint8Array::from(bytes).into()],
    )?
    .dyn_into()?;
    let d = JsFuture::from(p).await?;
    Ok(js_sys::Uint8Array::new(&d)
        .to_vec()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// The size of the file at the server in MB, when the server says: a request for the first byte only, whose answer carries the total in
/// `content-range` (a plain HEAD does not survive the redirects of a file host).
async fn size_mb(url: &str) -> Option<f64> {
    let o = Object::new();
    let h = Object::new();
    Reflect::set(&h, &"range".into(), &"bytes=0-0".into()).ok()?;
    Reflect::set(&o, &"headers".into(), &h).ok()?;
    let p: js_sys::Promise = call(&win().into(), "fetch", &[url.into(), o.into()])
        .ok()?
        .dyn_into()
        .ok()?;
    let r: web_sys::Response = JsFuture::from(p).await.ok()?.dyn_into().ok()?;
    let total = call(&get(r.as_ref(), "headers"), "get", &["content-range".into()])
        .ok()?
        .as_string()?;
    total.rsplit('/').next()?.parse::<f64>().ok().map(|b| b / 1e6)
}

/// "huggingface.co" for a file at its original source, "this server" for one stored next to the page.
fn host_of(url: &str) -> String {
    match url.strip_prefix("https://").and_then(|r| r.split('/').next()) {
        Some(h) => h.to_string(),
        None => "this server".to_string(),
    }
}

/// Writes the bytes to a file the user chose (`handle`, from the save picker) or, where the browser has no picker (Android), as a download.
async fn write_file(handle: &JsValue, name: &str, bytes: &[u8]) -> Result<(), JsValue> {
    let arr = js_sys::Uint8Array::from(bytes);
    if !handle.is_null() && !handle.is_undefined() {
        let p: js_sys::Promise = call(handle, "createWritable", &[])?.dyn_into()?;
        let w = JsFuture::from(p).await?;
        let p: js_sys::Promise = call(&w, "write", &[arr.into()])?.dyn_into()?;
        JsFuture::from(p).await?;
        let p: js_sys::Promise = call(&w, "close", &[])?.dyn_into()?;
        JsFuture::from(p).await?;
        return Ok(());
    }
    let blob = Reflect::construct(
        &get(&win().into(), "Blob").unchecked_into::<js_sys::Function>(),
        &Array::of1(&Array::of1(&arr)),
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
    let size = size_mb(url).await;
    text("md-title", name);
    text(
        "md-text",
        &format!(
            "This network is not in this browser yet{}. Download it from {} (it is kept in this browser), download it and also save a copy to a file, or load a copy you saved before.",
            size.map(|s| format!(" ({s:.0} MB)")).unwrap_or_default(),
            host_of(url)
        ),
    );
    message("", false);
    show(true);
    let result = loop {
        let p = js_sys::Promise::new(&mut |res, _| WAIT.with(|w| *w.borrow_mut() = Some(res)));
        let ev: Array = JsFuture::from(p).await?.dyn_into()?;
        let (kind, payload) = (ev.get(0).as_string().unwrap_or_default(), ev.get(1));
        match kind.as_str() {
            "file" => {
                message("Reading the file…", false);
                let b: js_sys::Promise = call(&payload, "arrayBuffer", &[])?.dyn_into()?;
                let bytes = js_sys::Uint8Array::new(&JsFuture::from(b).await?).to_vec();
                let sha = sha256_hex(&bytes).await?;
                if sha == want {
                    break Ok(bytes);
                }
                message(
                    &format!(
                        "That file is not the one the server publishes for {name} (its sha256 starts {}, expected {}). Choose another file or download it.",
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
                message("Downloading…", false);
                let bytes = match fetch_bytes(url).await {
                    Ok(b) => b,
                    Err(e) => {
                        message(&format!("The download failed: {}", err_text(&e)), true);
                        continue;
                    }
                };
                let sha = sha256_hex(&bytes).await?;
                if sha != want {
                    message(
                        &format!(
                            "The server sent a file whose sha256 starts {} but {name} should start {}: not saved.",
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
                    message(&format!("The file could not be written: {}", err_text(&e)), true);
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
