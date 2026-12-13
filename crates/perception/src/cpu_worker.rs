//! The CPU side of the networks: a Web Worker that runs the multi-threaded build (`pkg-mt`, its own rayon pool) and holds one planned
//! copy of every network. The page (the WebGPU build, one thread) sends it a network once (`load`), then a picture per pass (`run`) and
//! gets the result back, so a pass on the CPU never blocks the page and can run at the same time as a pass on the graphics card.
//!
//! Page side: `Remote` (this file, every build). Worker side: `cpu_worker_start` and `handle` (only the `threads` build). The worker script
//! `web/cpu.js` is three lines: import the package, `init()`, `cpu_worker_start()`.
//!
//! Messages (plain objects; `id` ties a reply to its request, no `id` = no reply):
//!   page -> worker  {id, t:"init", threads}                      -> {id, ok, threads}
//!                   {id, t:"load", bytes, shape, name}            -> {id, ok, net, work}   (parse + plan, `bytes` is transferred)
//!                   {id, t:"run", net, input}                     -> {id, ok, out, ms}     (`input` and `out` are transferred buffers)
//!                   {t:"drop", net}
//!   worker -> page  {id:0, ok:true}  once, when the script has started (the handshake)
//! Every failure comes back as {id, ok:false, error}; a worker that dies (panic, out of memory) rejects all waiting calls.
use crate::*;
use std::collections::HashMap;
use std::rc::Rc;

// ------------------------------------------------------------------------------------------------------------------------------
// Page side
// ------------------------------------------------------------------------------------------------------------------------------

type Waiter = (js_sys::Function, js_sys::Function);

pub(crate) struct Remote {
    worker: web_sys::Worker,
    next: Cell<u32>,
    waiting: RefCell<HashMap<u32, Waiter>>,
    dead: RefCell<Option<String>>,
    threads: Cell<usize>,
}

thread_local! {
    static REMOTE: RefCell<Option<Rc<Remote>>> = const { RefCell::new(None) };
    static STARTING: Cell<bool> = const { Cell::new(false) };
}

/// The running worker, if there is one.
pub(crate) fn remote() -> Option<Rc<Remote>> {
    REMOTE.with(|r| r.borrow().clone())
}

/// Threads of the worker's pool (0 when no worker runs).
pub(crate) fn threads() -> usize {
    remote().map_or(0, |r| r.threads.get())
}

/// Why a CPU worker cannot run here, or None when it can: the threaded build needs shared memory, which only a cross-origin isolated page
/// has (the service worker `sw.js` makes the page one).
pub(crate) fn unavailable() -> Option<String> {
    if !is_isolated() {
        // what the browser says about the parts that make a page isolated, so the cause can be read from the message
        let win = crate::win();
        let nav: JsValue = win.navigator().into();
        let sw = crate::get(&nav, "serviceWorker");
        let supported = !sw.is_undefined() && !sw.is_null();
        let controlled = supported && {
            let c = crate::get(&sw, "controller");
            !c.is_undefined() && !c.is_null()
        };
        let tried = win
            .session_storage()
            .ok()
            .flatten()
            .and_then(|s| s.get_item("fsd-coi-tried").ok().flatten())
            .is_some();
        let yn = |b: bool| if b { "yes" } else { "no" };
        return Some(format!(
            "the page is not cross-origin isolated (the service worker that adds the headers is not active), so the CPU worker cannot have threads. \
             Secure page: {}. Service workers in this browser: {}. This page is controlled by one: {}. Reloaded once already to get it: {}. \
             Reload the page once; if it stays, open it in Chrome itself (not inside another app) and clear this site's data.",
            yn(win.is_secure_context()),
            yn(supported),
            yn(controlled),
            yn(tried)
        ));
    }
    None
}

/// Starts the CPU worker once and waits until its thread pool is ready. A second caller waits for the start that is running.
pub(crate) async fn start() -> Result<usize, JsValue> {
    while STARTING.with(Cell::get) {
        sleep(50).await;
    }
    if let Some(r) = remote() {
        return Ok(r.threads.get());
    }
    if let Some(why) = unavailable() {
        return Err(JsValue::from_str(&format!(
            "The CPU worker cannot start: {why}"
        )));
    }
    STARTING.with(|s| s.set(true));
    let r = start_now().await;
    STARTING.with(|s| s.set(false));
    r.map_err(|e| JsValue::from_str(&format!("The CPU worker did not start: {}", err_text(&e))))
}

async fn start_now() -> Result<usize, JsValue> {
    let opts = web_sys::WorkerOptions::new();
    opts.set_type(web_sys::WorkerType::Module);
    let worker = web_sys::Worker::new_with_options("cpu.js", &opts)?;
    let me = Rc::new(Remote {
        worker,
        next: Cell::new(0),
        waiting: RefCell::new(HashMap::new()),
        dead: RefCell::new(None),
        threads: Cell::new(0),
    });
    // the handshake waits under id 0, registered before the first message can arrive
    let hello = js_sys::Promise::new(&mut |res, rej| {
        me.waiting.borrow_mut().insert(0, (res, rej));
    });
    let m = me.clone();
    let on_msg =
        Closure::<dyn FnMut(web_sys::MessageEvent)>::new(move |e: web_sys::MessageEvent| {
            m.reply(e.data())
        });
    me.worker
        .set_onmessage(Some(on_msg.as_ref().unchecked_ref()));
    on_msg.forget();
    let m = me.clone();
    let on_err = Closure::<dyn FnMut(web_sys::Event)>::new(move |e: web_sys::Event| {
        let text = get(&e, "message").as_string().unwrap_or_else(|| {
            "the worker script failed to load or stopped (see the browser console)".into()
        });
        let file = get(&e, "filename").as_string().unwrap_or_default();
        m.die(&if file.is_empty() {
            text
        } else {
            format!("{text} ({file})")
        });
    });
    me.worker.set_onerror(Some(on_err.as_ref().unchecked_ref()));
    on_err.forget();
    JsFuture::from(hello).await?;
    let cores = get(&win().navigator().into(), "hardwareConcurrency")
        .as_f64()
        .unwrap_or(2.0) as usize;
    let n = if settings::is("threads", "half") {
        cores / 2
    } else {
        cores
    }
    .clamp(1, 8);
    let msg = js_sys::Object::new();
    set(&msg, "t", "init".into());
    set(&msg, "threads", (n as f64).into());
    let r = me.call(&msg, &js_sys::Array::new()).await?;
    let got = get(&r, "threads").as_f64().unwrap_or(n as f64) as usize;
    me.threads.set(got);
    REMOTE.with(|x| *x.borrow_mut() = Some(me));
    stats::refresh();
    Ok(got)
}

fn set(o: &js_sys::Object, k: &str, v: JsValue) {
    let _ = js_sys::Reflect::set(o, &JsValue::from_str(k), &v);
}

impl Remote {
    fn reply(&self, data: JsValue) {
        let id = get(&data, "id").as_f64().map(|v| v as u32);
        let Some(id) = id else { return };
        let Some((res, rej)) = self.waiting.borrow_mut().remove(&id) else {
            return;
        };
        if get(&data, "ok").as_bool() == Some(true) {
            let _ = res.call1(&JsValue::NULL, &data);
        } else {
            let e = get(&data, "error")
                .as_string()
                .unwrap_or_else(|| "the worker answered with an error without a text".into());
            let _ = rej.call1(&JsValue::NULL, &JsValue::from_str(&e));
        }
    }

    /// The worker is gone: every call waiting for it, and every later one, fails with this text.
    fn die(&self, why: &str) {
        *self.dead.borrow_mut() = Some(why.to_string());
        let all: Vec<Waiter> = self.waiting.borrow_mut().drain().map(|(_, w)| w).collect();
        for (_, rej) in all {
            let _ = rej.call1(&JsValue::NULL, &JsValue::from_str(why));
        }
        let m = format!("The CPU worker stopped: {why}");
        out(&m);
        status(&m, true);
    }

    async fn call(
        &self,
        msg: &js_sys::Object,
        transfer: &js_sys::Array,
    ) -> Result<JsValue, JsValue> {
        if let Some(why) = self.dead.borrow().clone() {
            return Err(JsValue::from_str(&format!("the CPU worker stopped: {why}")));
        }
        let id = self.next.get() + 1;
        self.next.set(id);
        set(msg, "id", (id as f64).into());
        let p = js_sys::Promise::new(&mut |res, rej| {
            self.waiting.borrow_mut().insert(id, (res, rej));
        });
        if let Err(e) = self.worker.post_message_with_transfer(msg, transfer) {
            self.waiting.borrow_mut().remove(&id);
            return Err(e);
        }
        JsFuture::from(p).await
    }

    /// Sends a network (the ONNX file's bytes) to be parsed and planned for `shape`. Returns its number in the worker and the work of one pass
    /// in multiply-adds.
    pub(crate) async fn load(
        &self,
        bytes: &[u8],
        extra: Option<&[u8]>,
        shape: &[usize],
        name: &str,
    ) -> Result<(u32, f64), JsValue> {
        let buf = js_sys::Uint8Array::new_with_length(bytes.len() as u32);
        buf.copy_from(bytes);
        let msg = js_sys::Object::new();
        set(&msg, "t", "load".into());
        set(&msg, "name", name.into());
        set(&msg, "bytes", buf.buffer().into());
        let dims = js_sys::Array::new();
        for s in shape {
            dims.push(&JsValue::from_f64(*s as f64));
        }
        set(&msg, "shape", dims.into());
        let transfer = js_sys::Array::of1(&buf.buffer());
        if let Some(x) = extra {
            let eb = js_sys::Uint8Array::new_with_length(x.len() as u32);
            eb.copy_from(x);
            set(&msg, "extra", eb.buffer().into());
            transfer.push(&eb.buffer());
        }
        let r = self.call(&msg, &transfer).await?;
        Ok((
            get(&r, "net").as_f64().unwrap_or(0.0) as u32,
            get(&r, "work").as_f64().unwrap_or(0.0),
        ))
    }

    /// One forward pass of network `net` on a flat NCHW input.
    pub(crate) async fn run(&self, net: u32, input: &[f32]) -> Result<Vec<f32>, JsValue> {
        let a = js_sys::Float32Array::new_with_length(input.len() as u32);
        a.copy_from(input);
        let msg = js_sys::Object::new();
        set(&msg, "t", "run".into());
        set(&msg, "net", (net as f64).into());
        set(&msg, "input", a.buffer().into());
        let transfer = js_sys::Array::of1(&a.buffer());
        let r = self.call(&msg, &transfer).await?;
        Ok(js_sys::Float32Array::new(&get(&r, "out")).to_vec())
    }

    pub(crate) fn drop_net(&self, net: u32) {
        let msg = js_sys::Object::new();
        set(&msg, "t", "drop".into());
        set(&msg, "net", (net as f64).into());
        let _ = self.worker.post_message(&msg);
    }
}

// ------------------------------------------------------------------------------------------------------------------------------
// Worker side (the threaded build, inside the Web Worker)
// ------------------------------------------------------------------------------------------------------------------------------

#[cfg(feature = "threads")]
mod worker_side {
    use super::*;
    use fsd_nn::onnx::Model;
    use fsd_nn::plan::Plan;

    thread_local! {
        static NETS: RefCell<HashMap<u32, Plan>> = RefCell::new(HashMap::new());
        static NEXT: Cell<u32> = const { Cell::new(0) };
    }

    fn post(msg: &js_sys::Object, transfer: &js_sys::Array) {
        let scope = js_sys::global();
        if let Err(e) = call(
            &scope,
            "postMessage",
            &[msg.clone().into(), transfer.clone().into()],
        ) {
            // nothing else can be done from here: the page times out on the missing answer and says so
            let _ = call(&get(&scope, "console"), "error", &[e]);
        }
    }

    fn fail(id: JsValue, why: &str) {
        let m = js_sys::Object::new();
        set(&m, "id", id);
        set(&m, "ok", false.into());
        set(&m, "error", why.into());
        post(&m, &js_sys::Array::new());
    }

    fn done(id: JsValue) -> js_sys::Object {
        let m = js_sys::Object::new();
        set(&m, "id", id);
        set(&m, "ok", true.into());
        m
    }

    fn handle(data: JsValue) {
        let id = get(&data, "id");
        match get(&data, "t").as_string().as_deref() {
            Some("init") => {
                let n = get(&data, "threads").as_f64().unwrap_or(1.0) as usize;
                wasm_bindgen_futures::spawn_local(async move {
                    match JsFuture::from(wasm_bindgen_rayon::init_thread_pool(n)).await {
                        Ok(_) => {
                            let m = done(id);
                            set(&m, "threads", (n as f64).into());
                            post(&m, &js_sys::Array::new());
                        }
                        Err(e) => fail(id, &format!("thread pool: {}", err_text(&e))),
                    }
                });
            }
            Some("load") => {
                let bytes = js_sys::Uint8Array::new(&get(&data, "bytes")).to_vec();
                let shape: Vec<usize> = js_sys::Array::from(&get(&data, "shape"))
                    .iter()
                    .map(|v| v.as_f64().unwrap_or(0.0) as usize)
                    .collect();
                let name = get(&data, "name").as_string().unwrap_or_default();
                let extra = get(&data, "extra");
                let extra =
                    (!extra.is_undefined()).then(|| js_sys::Uint8Array::new(&extra).to_vec());
                let planned = Model::from_parts(&bytes, extra.as_deref())
                    .and_then(|m| Plan::from_model(m, &shape))
                    .map_err(|e| format!("{name}: {e}"));
                match planned {
                    Ok(plan) => {
                        let work = plan.work();
                        let net = NEXT.with(|n| {
                            n.set(n.get() + 1);
                            n.get()
                        });
                        NETS.with(|n| n.borrow_mut().insert(net, plan));
                        let m = done(id);
                        set(&m, "net", (net as f64).into());
                        set(&m, "work", work.into());
                        post(&m, &js_sys::Array::new());
                    }
                    Err(e) => fail(id, &e),
                }
            }
            Some("run") => {
                let net = get(&data, "net").as_f64().unwrap_or(0.0) as u32;
                let input = js_sys::Float32Array::new(&get(&data, "input")).to_vec();
                let t0 = js_sys::Date::now();
                let r = NETS.with(|n| match n.borrow().get(&net) {
                    Some(p) => p.run(&input).and_then(|t| t.into_floats()),
                    None => Err(format!("the worker has no network {net}")),
                });
                match r {
                    Ok(out) => {
                        let a = js_sys::Float32Array::new_with_length(out.len() as u32);
                        a.copy_from(&out);
                        let m = done(id);
                        set(&m, "out", a.buffer().into());
                        set(&m, "ms", (js_sys::Date::now() - t0).into());
                        post(&m, &js_sys::Array::of1(&a.buffer()));
                    }
                    Err(e) => fail(id, &e),
                }
            }
            Some("drop") => {
                let net = get(&data, "net").as_f64().unwrap_or(0.0) as u32;
                NETS.with(|n| n.borrow_mut().remove(&net));
            }
            other => fail(
                id,
                &format!("the worker does not know the message {other:?}"),
            ),
        }
    }

    /// Called by `web/cpu.js` once the package is loaded: listens for the page's messages and says hello.
    #[wasm_bindgen]
    pub fn cpu_worker_start() {
        console_error_panic_hook::set_once();
        let scope = js_sys::global();
        let on = Closure::<dyn FnMut(web_sys::MessageEvent)>::new(|e: web_sys::MessageEvent| {
            handle(e.data())
        });
        let _ = js_sys::Reflect::set(&scope, &"onmessage".into(), on.as_ref());
        on.forget();
        post(&done(JsValue::from_f64(0.0)), &js_sys::Array::new());
    }
}
