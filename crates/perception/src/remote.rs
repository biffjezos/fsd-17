//! Compute = Remote: the depth and segmentation passes run on the remote server (`crates/server`, docs/SERVER.md) instead of this device.
//!
//! One pass = one request. The picture is the network's own input (the page has already averaged the camera picture down to the network
//! size), sent as an `FSDP` picture (`birdseye_core::fsdp`, lossless mode: the server gets exactly the bytes the page has), and the answer
//! is the `FSDR` format of `birdseye_core::wire` (depth in 1/256 m, the class map at a quarter of the segmentation input; deflated, lossless).
//!
//! Rules (Biff's NO FALLBACKS): Remote is only used when the user chose it, never by Auto; a wrong address, a refused token, a server that
//! is down or answers with an error is shown with the server's own words and the pass fails; nothing runs on this device instead. The
//! address must be https:// (the page is served over https; a browser blocks plain http from it) except for a server on this machine.
use crate::*;
use birdseye_core::{fsdp, wire};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the user chose the remote server for the networks.
pub(crate) fn wanted() -> bool {
    settings::is("compute", "remote")
}

/// Address (no trailing slash) and token, checked.
fn conf() -> Result<(String, String), JsValue> {
    let url = settings::get("remote-url").trim().to_string();
    let token = settings::get("remote-token").trim().to_string();
    if url.is_empty() {
        return Err("No server address set (Settings, Development, Where the work runs).".into());
    }
    if token.is_empty() {
        return Err("No server token set (Settings, Development, Where the work runs).".into());
    }
    let local = url.strip_prefix("http://").is_some_and(|r| {
        ["localhost", "127.0.0.1", "[::1]"].iter().any(|h| {
            r.strip_prefix(h)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with([':', '/']))
        })
    });
    let rest = match url.strip_prefix("https://") {
        Some(r) => r,
        None if local => url.trim_start_matches("http://"),
        None => {
            return Err(JsValue::from_str(&format!(
                "The server address {url} is not allowed: it must start with https:// (this page is served over https and the browser blocks plain http from it); http:// works only for localhost."
            )))
        }
    };
    if rest.is_empty() || rest.contains(char::is_whitespace) {
        return Err(format!("The server address {url} has no host.").into());
    }
    Ok((url.trim_end_matches('/').to_string(), token))
}

/// The host part of the address, for messages.
pub(crate) fn host() -> String {
    let u = settings::get("remote-url");
    u.trim()
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .split('/')
        .next()
        .unwrap_or("")
        .to_string()
}

fn page_origin() -> String {
    win().location().origin().unwrap_or_default()
}

/// A failed fetch (no answer at all). A browser gives the same error for an unreachable server and for a server that refuses this page's
/// origin, so both reasons are named.
fn unreachable(_base: &str, e: &JsValue) -> JsValue {
    JsValue::from_str(&format!(
        "No answer from the server ({}). Off, wrong address, or FSD_ORIGIN lacks {}.",
        err_text(e),
        page_origin()
    ))
}

/// Whether an error is a lost connection (no answer, or a pass that stalled three times), not a refusal: a live run waits and goes on.
pub(crate) fn is_connection_error(e: &JsValue) -> bool {
    err_text(e).starts_with("No answer from")
}

/// What the server said when it refused: its own text.
async fn refusal(base: &str, r: &web_sys::Response) -> JsValue {
    let body = match r.text() {
        Ok(p) => JsFuture::from(p)
            .await
            .ok()
            .and_then(|v| v.as_string())
            .unwrap_or_default(),
        Err(_) => String::new(),
    };
    let hint = match r.status() {
        401 => " (check the token)",
        403 => " (FSD_ORIGIN must list this page)",
        _ => "",
    };
    JsValue::from_str(&format!(
        "The remote server {base} answered {}: {}{hint}",
        r.status(),
        body.trim()
    ))
}

async fn send(
    base: &str,
    token: &str,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    signal: Option<&JsValue>,
) -> Result<web_sys::Response, JsValue> {
    let init = js_sys::Object::new();
    let set = |o: &js_sys::Object, k: &str, v: JsValue| js_sys::Reflect::set(o, &k.into(), &v);
    set(&init, "method", method.into())?;
    set(&init, "mode", "cors".into())?;
    set(&init, "cache", "no-store".into())?;
    set(&init, "credentials", "omit".into())?;
    let headers = js_sys::Object::new();
    set(&headers, "Authorization", format!("Bearer {token}").into())?;
    if let Some(b) = body {
        set(&headers, "Content-Type", "application/octet-stream".into())?;
        let a = js_sys::Uint8Array::new_with_length(b.len() as u32);
        a.copy_from(b);
        set(&init, "body", a.into())?;
    }
    set(&init, "headers", headers.into())?;
    if let Some(sig) = signal {
        set(&init, "signal", sig.clone())?;
    }
    let url = format!("{base}{path}");
    let p: js_sys::Promise =
        call(&win().into(), "fetch", &[url.into(), init.into()])?.dyn_into()?;
    let r: web_sys::Response = JsFuture::from(p)
        .await
        .map_err(|e| unreachable(base, &e))?
        .dyn_into()?;
    if r.ok() {
        Ok(r)
    } else {
        Err(refusal(base, &r).await)
    }
}

/// One request to the remote server with the token from the settings (the training routes use this): the answer when the status is 2xx,
/// the server's own words otherwise.
pub(crate) async fn request(
    method: &str,
    path: &str,
    body: Option<&[u8]>,
) -> Result<web_sys::Response, JsValue> {
    let (base, token) = conf()?;
    send(&base, &token, method, path, body, None).await
}

/// Asks the server what it is (needs the token): returns a line for the user. Called when the networks are "loaded" and by the test
/// button, so a wrong address or token shows at once and not at the first picture.
pub(crate) async fn check() -> Result<String, JsValue> {
    let (base, token) = conf()?;
    let t = now();
    let r = send(&base, &token, "GET", "/v1/info", None, None).await?;
    let text = JsFuture::from(r.text()?)
        .await?
        .as_string()
        .unwrap_or_default();
    let info = js_sys::JSON::parse(&text).map_err(|_| {
        JsValue::from_str(&format!(
            "{base} is not a remote server: /v1/info did not answer JSON"
        ))
    })?;
    let field = |k: &str| get(&info, k).as_string().unwrap_or_default();
    // a server older than the build id says "no build id": it cannot take the newer network files
    let build = Some(field("build"))
        .filter(|b| !b.is_empty())
        .unwrap_or_else(|| "no build id (old image)".into());
    Ok(format!(
        "{} (build {build}) · {} · {:.0} ms",
        field("server"),
        field("backend"),
        now() - t
    ))
}

/// What a remote network is: which picture it takes and the name the server knows it by.
#[derive(Clone)]
pub(crate) struct Spec {
    pub kind: fsdp::Kind,
    /// `outdoor-small-518` (depth) or `384x768` (segmentation, height x width as the picture is: turned for a portrait picture)
    pub name: String,
    pub w: usize,
    pub h: usize,
}

/// Numbers of the last passes, for the statistics.
#[derive(Default)]
pub(crate) struct Counters {
    pub passes: AtomicU64,
    pub sent: AtomicU64,
    pub received: AtomicU64,
    /// whole request in ms, the server's own network time in ms (both as f32 bits of the last pass)
    pub last_ms: AtomicU64,
    pub server_ms: AtomicU64,
    pub encode_ms: AtomicU64,
}

/// A pass that takes longer than this is cancelled and asked again (the server's own time is 20-150 ms; passes take 1-3 s through the tunnel).
const PASS_TIMEOUT_MS: i32 = 8000;
/// The first pass of a network on the server (kernels are built on the card).
const FIRST_TIMEOUT_MS: i32 = 15000;
const TRIES: u32 = 3;

enum Stall {
    Slow,
    Failed(JsValue),
}

/// One request and its whole answer, cancelled after `limit` ms.
async fn timed_pass(
    base: &str,
    token: &str,
    path: &str,
    body: &[u8],
    limit: i32,
) -> Result<Vec<u8>, Stall> {
    let global = js_sys::global();
    let ctor = js_sys::Reflect::get(&global, &"AbortController".into()).map_err(Stall::Failed)?;
    let ctl = js_sys::Reflect::construct(
        &ctor.unchecked_into::<js_sys::Function>(),
        &js_sys::Array::new(),
    )
    .map_err(Stall::Failed)?;
    let signal = js_sys::Reflect::get(&ctl, &"signal".into()).map_err(Stall::Failed)?;
    let fired = std::rc::Rc::new(std::cell::Cell::new(false));
    let cb = {
        let (ctl, fired) = (ctl.clone(), fired.clone());
        Closure::<dyn FnMut()>::new(move || {
            fired.set(true);
            let _ = call(&ctl, "abort", &[]);
        })
    };
    let timer = win()
        .set_timeout_with_callback_and_timeout_and_arguments_0(cb.as_ref().unchecked_ref(), limit)
        .map_err(Stall::Failed)?;
    let res = async {
        let r = send(base, token, "POST", path, Some(body), Some(&signal)).await?;
        let buf = JsFuture::from(r.array_buffer()?)
            .await
            .map_err(|e| unreachable(base, &e))?;
        Ok::<Vec<u8>, JsValue>(js_sys::Uint8Array::new(&buf).to_vec())
    }
    .await;
    win().clear_timeout_with_handle(timer);
    match res {
        Ok(b) => Ok(b),
        Err(_) if fired.get() => Err(Stall::Slow),
        Err(e) => Err(Stall::Failed(e)),
    }
}

/// Runs one network pass on the server. `input` is the network's normalised input (as for a local pass).
pub(crate) async fn run(spec: &Spec, c: &Counters, input: &[f32]) -> Result<wire::Reply, JsValue> {
    let (base, token) = conf()?;
    let t0 = now();
    let rgb = birdseye_core::resize::rgb8_from_imagenet(spec.w, spec.h, input);
    let body = fsdp::encode(spec.kind, fsdp::Mode::Lossless, spec.w, spec.h, &rgb)
        .map_err(|e| JsValue::from_str(&e))?;
    let t1 = now();
    let q = match spec.kind {
        fsdp::Kind::Depth => "depth",
        fsdp::Kind::Seg => "seg",
    };
    // A pass through the free tunnel sometimes hangs for 25-35 s (measured: server 140 ms, the rest waiting). A pass that has not finished
    // within PASS_TIMEOUT_MS is cancelled and the SAME request goes to the SAME server again (said on screen, at most TRIES times);
    // the first pass of a network may take longer (the card builds its kernels). Never another place.
    let limit = if c.passes.load(Relaxed) == 0 {
        FIRST_TIMEOUT_MS
    } else {
        PASS_TIMEOUT_MS
    };
    let path = format!("/v1/frame?{q}={}", spec.name);
    let mut attempt = 1;
    let bytes = loop {
        match timed_pass(&base, &token, &path, &body, limit).await {
            Ok(b) => break b,
            Err(Stall::Slow) if attempt < TRIES => {
                attempt += 1;
                status(&format!("Server slow. Retry {attempt}/{TRIES}"), true);
            }
            Err(Stall::Slow) => {
                return Err(format!(
                    "No answer from the server ({TRIES} tries, {} s each).",
                    limit / 1000
                )
                .into())
            }
            Err(Stall::Failed(e)) => return Err(e),
        }
    };
    let reply = wire::decode(&bytes).map_err(|e| {
        JsValue::from_str(&format!("The remote server's answer cannot be read: {e}"))
    })?;
    c.passes.fetch_add(1, Relaxed);
    c.sent.fetch_add(body.len() as u64, Relaxed);
    c.received.fetch_add(bytes.len() as u64, Relaxed);
    c.last_ms.store((now() - t0).to_bits(), Relaxed);
    c.encode_ms.store((t1 - t0).to_bits(), Relaxed);
    let server = match spec.kind {
        fsdp::Kind::Depth => reply.ms_depth,
        fsdp::Kind::Seg => reply.ms_seg,
    };
    c.server_ms.store(f64::from(server).to_bits(), Relaxed);
    Ok(reply)
}

/// One line for the statistics.
pub(crate) fn describe(spec: &Spec, c: &Counters) -> String {
    let n = c.passes.load(Relaxed);
    if n == 0 {
        return format!("remote server {} · {} · no pass yet", host(), spec.name);
    }
    let f = |a: &AtomicU64| f64::from_bits(a.load(Relaxed));
    format!(
        "remote server {} · {} · {n} passes · last {:.0} ms (picture {:.0} ms to pack, server network {:.0} ms) · {:.0} KB sent and {:.0} KB received per pass",
        host(),
        spec.name,
        f(&c.last_ms),
        f(&c.encode_ms),
        f(&c.server_ms),
        c.sent.load(Relaxed) as f64 / n as f64 / 1000.0,
        c.received.load(Relaxed) as f64 / n as f64 / 1000.0
    )
}

/// The Test button: what the server says, or why it does not.
pub(crate) fn test_button() {
    wasm_bindgen_futures::spawn_local(async {
        status("Contacting the server…", false);
        match check().await {
            Ok(line) => {
                let m = format!("Server reachable: {line}");
                out(&m);
                status(&m, false);
            }
            Err(e) => {
                let m = err_text(&e);
                out(&m);
                status(&m, true);
            }
        }
    });
}

// ---- the server's own networks: what it has, asking it to fetch one, sending it one of our own
//
// Nothing here puts a network into this browser: the list is a few hundred bytes of JSON, a fetch is the SERVER downloading from the
// original source, and a send streams the file from the disk to the server (the page never reads it into memory except to compute its sha256
// in 8 MB steps).

/// `GET /v1/models` as JSON, or Err. A server of an older image answers 404: that is `Ok(None)` (it cannot say what it has; passes decide).
async fn models_json() -> Result<Option<JsValue>, JsValue> {
    let (base, token) = conf()?;
    match send(&base, &token, "GET", "/v1/models", None, None).await {
        Ok(r) => {
            let text = JsFuture::from(r.text()?)
                .await?
                .as_string()
                .unwrap_or_default();
            js_sys::JSON::parse(&text)
                .map(Some)
                .map_err(|_| JsValue::from_str("The server's network list is not JSON"))
        }
        Err(e) if err_text(&e).contains("answered 404") => Ok(None),
        Err(e) => Err(e),
    }
}

fn entries(list: &JsValue, key: &str) -> Vec<JsValue> {
    js_sys::Array::from(&get(list, key)).iter().collect()
}

/// The id of the server's network a request name belongs to: `outdoor-large-518` is `outdoor-large`, `192x384` is `segformer`.
fn net_id(name: &str) -> String {
    if name.contains('x') && !name.contains('-') {
        return "segformer".into();
    }
    name.splitn(3, '-').take(2).collect::<Vec<_>>().join("-")
}

/// Makes sure the server HAS the network `name` before the page says it runs there: an error that names the state when it does not.
pub(crate) async fn ensure_net(name: &str) -> Result<(), JsValue> {
    let Some(list) = models_json().await? else {
        out("The server cannot list its networks (older image)");
        return Ok(());
    };
    if let Some(rest) = name.strip_prefix("custom-") {
        let id = rest.rsplit_once('-').map(|(i, _)| i).unwrap_or(rest);
        return if entries(&list, "custom")
            .iter()
            .any(|c| get(c, "id").as_string().as_deref() == Some(id))
        {
            Ok(())
        } else {
            Err(format!("Server lacks {name}: send the file first").into())
        };
    }
    let id = net_id(name);
    let Some(e) = entries(&list, "nets")
        .into_iter()
        .find(|e| get(e, "id").as_string().as_deref() == Some(&id))
    else {
        return Err(format!("Server does not know {id}").into());
    };
    let state = get(&e, "state").as_string().unwrap_or_default();
    if state != "ready" {
        return Err(format!("Server {id}: {state}. Fetch it in Development").into());
    }
    let size = name.rsplit('-').next().and_then(|n| n.parse::<u32>().ok());
    let sizes: Vec<u32> = js_sys::Array::from(&get(&e, "sizes"))
        .iter()
        .filter_map(|v| v.as_f64().map(|f| f as u32))
        .collect();
    if let Some(s) = size.filter(|_| !sizes.is_empty()) {
        if !sizes.contains(&s) {
            return Err(format!("Server has {id} at {sizes:?} px, not {s}").into());
        }
    }
    Ok(())
}

fn mbytes(v: f64) -> String {
    format!("{:.0} MB", v / 1e6)
}

/// Draws the server's list under the button: one row per network with its state and, where it is missing, a Fetch button.
fn draw_list(list: &JsValue) {
    let host: web_sys::HtmlElement = el("remote-list");
    host.set_inner_html("");
    let doc = win().document().expect("document");
    let row = |text: &str, id: Option<&str>| {
        let d = doc.create_element("div").expect("div");
        d.set_class_name("d-flex justify-content-between align-items-center gap-2 py-1");
        let t = doc.create_element("span").expect("span");
        t.set_text_content(Some(text));
        let _ = d.append_child(&t);
        if let Some(id) = id {
            let b = doc.create_element("button").expect("button");
            b.set_class_name("btn btn-outline-secondary btn-sm");
            b.set_text_content(Some("Fetch"));
            let id = id.to_string();
            let c = Closure::<dyn FnMut()>::new(move || {
                let id = id.clone();
                wasm_bindgen_futures::spawn_local(async move { fetch_net(&id).await });
            });
            let _ = b.add_event_listener_with_callback("click", c.as_ref().unchecked_ref());
            c.forget();
            let _ = d.append_child(&b);
        }
        let _ = host.append_child(&d);
    };
    let mut any_running = false;
    for e in entries(list, "nets") {
        let id = get(&e, "id").as_string().unwrap_or_default();
        let state = get(&e, "state").as_string().unwrap_or_default();
        let bytes = get(&e, "bytes").as_f64().unwrap_or(0.0);
        let have = get(&e, "have").as_f64().unwrap_or(0.0);
        let licence = get(&e, "licence").as_string().unwrap_or_default();
        let shown = match state.as_str() {
            "downloading" => {
                any_running = true;
                format!("{} of {}", mbytes(have), mbytes(bytes))
            }
            "ready" => format!("ready · {}", mbytes(bytes)),
            s => format!("{s} · {}", mbytes(bytes)),
        };
        let fetchable = state == "missing" || state.starts_with("failed");
        row(
            &format!("{id} · {shown} · {licence}"),
            fetchable.then_some(id.as_str()),
        );
    }
    for c in entries(list, "custom") {
        row(
            &format!(
                "custom-{} · {}",
                get(&c, "id").as_string().unwrap_or_default(),
                mbytes(get(&c, "bytes").as_f64().unwrap_or(0.0))
            ),
            None,
        );
    }
    if any_running {
        // the server is downloading: look again in a moment (a fetch of 1.3 GB takes minutes)
        wasm_bindgen_futures::spawn_local(async {
            sleep(2500).await;
            show_list().await;
        });
    }
}

/// The list button: asks the server and draws what it says, or the reason it cannot.
pub(crate) async fn show_list() {
    match models_json().await {
        Ok(Some(l)) => draw_list(&l),
        Ok(None) => status("Server has no network list (older image)", true),
        Err(e) => status(&err_text(&e), true),
    }
}

async fn fetch_net(id: &str) {
    let r = async {
        let (base, token) = conf()?;
        send(
            &base,
            &token,
            "POST",
            &format!("/v1/models/fetch?id={id}"),
            None,
            None,
        )
        .await
    }
    .await;
    match r {
        Ok(_) => status(&format!("Server fetches {id}"), false),
        Err(e) => status(&err_text(&e), true),
    }
    show_list().await;
}

/// The id a file name makes: lower case letters, digits and `_` (at most 40).
fn id_of(file_name: &str) -> String {
    let stem = file_name.rsplit_once('.').map(|(s, _)| s).unwrap_or(file_name);
    let id: String = stem
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .take(40)
        .collect();
    if id.is_empty() {
        "net".into()
    } else {
        id
    }
}

/// Sends the chosen ONNX file to the server: its sha256 is computed here in steps, then the browser streams the file itself as the body.
pub(crate) async fn send_file(file: JsValue) {
    let name = get(&file, "name").as_string().unwrap_or_default();
    let size = get(&file, "size").as_f64().unwrap_or(0.0);
    let id = id_of(&name);
    status(&format!("Checking {name} ({})…", mbytes(size)), false);
    let sha = match models::sha256_blob(&file).await {
        Ok(s) => s,
        Err(e) => return status(&err_text(&e), true),
    };
    status(&format!("Sending {name} ({})…", mbytes(size)), false);
    let r = async {
        let (base, token) = conf()?;
        let init = js_sys::Object::new();
        let set = |o: &js_sys::Object, k: &str, v: JsValue| js_sys::Reflect::set(o, &k.into(), &v);
        set(&init, "method", "PUT".into())?;
        set(&init, "mode", "cors".into())?;
        set(&init, "credentials", "omit".into())?;
        let headers = js_sys::Object::new();
        set(&headers, "Authorization", format!("Bearer {token}").into())?;
        set(&headers, "Content-Type", "application/octet-stream".into())?;
        set(&init, "headers", headers.into())?;
        set(&init, "body", file.clone())?;
        // a bad connection must end in a message, not in "Sending…" for ever
        let abort = get(&win().into(), "AbortSignal");
        set(&init, "signal", call(&abort, "timeout", &[(30.0 * 60e3).into()])?)?;
        let url = format!("{base}/v1/models/custom/{id}?sha256={sha}");
        let p: js_sys::Promise =
            call(&win().into(), "fetch", &[url.into(), init.into()])?.dyn_into()?;
        let resp: web_sys::Response = JsFuture::from(p)
            .await
            .map_err(|e| unreachable(&base, &e))?
            .dyn_into()?;
        if resp.ok() {
            Ok(())
        } else {
            Err(refusal(&base, &resp).await)
        }
    }
    .await;
    match r {
        Ok(()) => {
            let m = format!("Server has custom-{id}. Name: custom-{id}-<size>");
            out(&m);
            status(&m, false);
        }
        Err(e) => status(&err_text(&e), true),
    }
    show_list().await;
}

/// The "Send ONNX file" button opens the file chooser; the chosen file is sent.
pub(crate) fn send_button() {
    let input: web_sys::HtmlInputElement = el("remote-onnx");
    input.set_value("");
    input.click();
}

pub(crate) fn bind_send() {
    let input: web_sys::HtmlInputElement = el("remote-onnx");
    let c = Closure::<dyn FnMut()>::new(move || {
        let input: web_sys::HtmlInputElement = el("remote-onnx");
        if let Some(f) = input.files().and_then(|l| l.get(0)) {
            wasm_bindgen_futures::spawn_local(send_file(f.into()));
        }
    });
    input.set_onchange(Some(c.as_ref().unchecked_ref()));
    c.forget();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_make_ids_and_back() {
        assert_eq!(net_id("outdoor-large-518"), "outdoor-large");
        assert_eq!(net_id("indoor-small-196"), "indoor-small");
        assert_eq!(net_id("192x384"), "segformer");
        assert_eq!(id_of("My Net-v2.onnx"), "my_net_v2");
        assert_eq!(id_of(".onnx"), "net");
    }
}
