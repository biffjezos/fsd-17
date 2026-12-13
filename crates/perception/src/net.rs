//! A network of the page: an ONNX file (`fsd_nn`), planned for one input size, that can run in two places: on the graphics card
//! (`gpu_nn`, on the page's thread) and on the CPU (`cpu_worker`: a Web Worker with its own threads). Depth and segmentation both use it.
//!
//! WHERE A PASS RUNS (the scheduler, one place for the rules):
//! * Default mapping: a network goes to the card when the page has one, else to the CPU worker. Everything else (tracker, memory, drawing,
//!   painting, the trainer's CPU steps) stays on the page's thread and is not scheduled here.
//! * Only a measurement changes that: a pass goes to the other place when (waiting for the default place + the pass time there) is more than
//!   25 % longer than (waiting for the other place + the pass time there), and the other place's pass time has been measured. So when the
//!   default place is busy with another network the pass overflows to the other one, even if that is slower, instead of waiting; and the
//!   next pass looks again, so it is back on the default as soon as that is free.
//! * The card is the trainer's while GPU training runs (`clean::gpu_reserved`): every pass goes to the CPU.
//! * Measuring: every real pass updates the time of the place it ran on (moving average). A background test with a made-up picture fills a
//!   place that has no time yet, and renews one that has not been used for five minutes, only when that place is free. Failures are shown.
//!
//! The user's setting Compute (auto / CPU only / WebGPU only) decides which places exist; a place that cannot start is an error, never a
//! reason to run somewhere else.
use crate::*;
use fsd_nn::onnx::Model;
#[cfg(feature = "gpu")]
use fsd_nn::plan::Plan;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Weak};

/// Where a pass runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Place {
    Cpu,
    Gpu,
}

impl Place {
    fn ix(self) -> usize {
        self as usize
    }
    pub(crate) fn name(self) -> &'static str {
        match self {
            Place::Cpu => "CPU",
            Place::Gpu => "GPU",
        }
    }
    fn other(self) -> Place {
        match self {
            Place::Cpu => Place::Gpu,
            Place::Gpu => Place::Cpu,
        }
    }
}

/// A pass is timed on a place after this many runs there (the first one is dropped: the card compiles its shaders on it).
const MEASURED: u32 = 2;
/// The other place takes a pass only when its total time (wait + pass) is below this share of the default place's.
const MARGIN: f64 = 0.8;
/// A place that has not run this network for this long is timed again by the background test (ms).
const RENEW_MS: f64 = 300_000.0;
/// What a pass with no measured time is assumed to occupy its place for (ms), so others do not queue behind it for ever.
const UNKNOWN_MS: f64 = 5_000.0;

thread_local! {
    /// One pass at a time per place: the card's buffers and the worker's threads are shared by all networks. `until` is when the running
    /// pass is expected to end (ms on the page clock).
    static BUSY: [Cell<bool>; 2] = const { [Cell::new(false), Cell::new(false)] };
    static UNTIL: [Cell<f64>; 2] = const { [Cell::new(0.0), Cell::new(0.0)] };
}

fn busy(p: Place) -> bool {
    BUSY.with(|b| b[p.ix()].get())
}
fn take(p: Place, expected_ms: f64) {
    BUSY.with(|b| b[p.ix()].set(true));
    UNTIL.with(|u| u[p.ix()].set(now() + expected_ms));
}
fn release(p: Place) {
    BUSY.with(|b| b[p.ix()].set(false));
}
/// How long a pass that wants `p` waits for it (ms): the rest of the pass running there.
fn wait_ms(p: Place) -> f64 {
    if busy(p) {
        (UNTIL.with(|u| u[p.ix()].get()) - now()).max(0.0)
    } else {
        0.0
    }
}

/// The weights of a network: the ONNX file's bytes (kept in the browser, see `fetch_weights`). Each place parses them into its own plan.
pub(crate) struct Weights {
    pub bytes: Vec<u8>,
    /// the checkpoint (`.safetensors`, from the network's original source) a graph file takes its weights from, when it names one
    pub extra: Option<Vec<u8>>,
    pub name: String,
}

/// The ONNX file `name` from the page's package directory and, when it is a graph without weights (`fsd.weights`), the weights file it
/// names (from its original source; the user decides how it comes here, see `models`).
pub(crate) async fn fetch_model(name: &str) -> Result<Weights, JsValue> {
    let bytes = fetch_weights(&format!("pkg-perception/{name}")).await?;
    let wname = Model::from_bytes(&bytes)
        .map_err(|e| JsValue::from_str(&format!("{name}: {e}")))?
        .weights_name()
        .map(str::to_string);
    let extra = match wname {
        Some(w) => Some(fetch_weights(&format!("pkg-perception/{w}")).await?),
        None => None,
    };
    // let the page repaint before the long, blocking steps that follow
    sleep(30).await;
    Ok(Weights {
        bytes,
        extra,
        name: name.to_string(),
    })
}

#[cfg(feature = "gpu")]
thread_local! {
    /// The graphics card, started once per page and shared by every network.
    static CARD: RefCell<Option<Arc<gpu_nn::Gpu>>> = const { RefCell::new(None) };
}

/// The card when something has started it already (the Render view draws on it without waiting).
#[cfg(feature = "gpu")]
pub(crate) fn card_now() -> Option<Arc<gpu_nn::Gpu>> {
    CARD.with(|c| c.borrow().clone())
}

/// Why the card is gone, when the browser took it away: every network built on it is dead until it is started again (`card`).
#[cfg(feature = "gpu")]
pub(crate) fn card_lost() -> Option<String> {
    CARD.with(|c| c.borrow().as_ref().and_then(|g| g.lost()))
}
#[cfg(not(feature = "gpu"))]
pub(crate) fn card_lost() -> Option<String> {
    None
}

/// The started graphics card (the first caller starts it; a card that was lost is started again, which is what loading the networks
/// again does, by a change of Compute or of a network size).
#[cfg(feature = "gpu")]
pub(crate) async fn card() -> Result<Arc<gpu_nn::Gpu>, JsValue> {
    if let Some(c) = CARD.with(|c| c.borrow().clone()) {
        if c.lost().is_none() {
            return Ok(c);
        }
    }
    let g = Arc::new(
        gpu_nn::Gpu::start()
            .await
            .map_err(|e| JsValue::from_str(&format!("WebGPU could not start: {e}")))?,
    );
    CARD.with(|c| *c.borrow_mut() = Some(g.clone()));
    Ok(g)
}

/// A network of the page, on the places the setting Compute allows.
pub(crate) struct Net {
    #[cfg(feature = "gpu")]
    gpu: Option<gpu_nn::GpuRunner>,
    /// the network's number in the CPU worker
    cpu: Option<u32>,
    /// mean time of a pass on each place in ms (CPU, GPU) and passes timed there; when each place last ran this network (page clock ms)
    /// the remote server, when the user chose Compute = Remote: this network then has no other place
    remote: Option<(crate::remote::Spec, crate::remote::Counters)>,
    ms: [AtomicU64; 2],
    runs: [AtomicU32; 2],
    last_ms: [AtomicU64; 2],
    /// real passes per place, and how many of them were not on the default place
    passes: [AtomicU32; 2],
    overflow: AtomicU32,
    input_len: usize,
}

impl Drop for Net {
    fn drop(&mut self) {
        if let (Some(id), Some(r)) = (self.cpu, cpu_worker::remote()) {
            r.drop_net(id);
        }
    }
}

/// Runs two futures at the same time on the page's thread and returns both results.
pub(crate) async fn join<A: std::future::Future, B: std::future::Future>(
    a: A,
    b: B,
) -> (A::Output, B::Output) {
    use std::task::Poll;
    let (mut a, mut b) = (Box::pin(a), Box::pin(b));
    let (mut ra, mut rb) = (None, None);
    std::future::poll_fn(|cx| {
        if ra.is_none() {
            if let Poll::Ready(v) = a.as_mut().poll(cx) {
                ra = Some(v);
            }
        }
        if rb.is_none() {
            if let Poll::Ready(v) = b.as_mut().poll(cx) {
                rb = Some(v);
            }
        }
        if ra.is_some() && rb.is_some() {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;
    (
        ra.expect("first future finished"),
        rb.expect("second future finished"),
    )
}

impl Net {
    /// Builds the network on the places that exist: `gpu` = the card (the weights are parsed, planned and uploaded here), `cpu` = the CPU
    /// worker (it parses and plans its own copy while the page does the card's part). Memory: the weights are held once per place.
    pub(crate) async fn new(
        w: &Weights,
        shape: Vec<usize>,
        gpu: bool,
        cpu: bool,
    ) -> Result<Arc<Net>, JsValue> {
        if !gpu && !cpu {
            return Err(
                "no place to run the network: neither the card nor the CPU worker is available"
                    .into(),
            );
        }
        let input_len = shape.iter().product();
        let cpu_part = async {
            if !cpu {
                return Ok(None);
            }
            let r = cpu_worker::remote().ok_or("the CPU worker is not running")?;
            r.load(&w.bytes, w.extra.as_deref(), &shape, &w.name)
                .await
                .map(|(id, _work)| Some(id))
                .map_err(|e| {
                    JsValue::from_str(&format!("{} on the CPU worker: {}", w.name, err_text(&e)))
                })
        };
        #[cfg(feature = "gpu")]
        let gpu_part = async {
            if !gpu {
                return Ok(None);
            }
            let card = card().await?;
            // let the CPU worker's message go out before this thread is busy planning
            sleep(0).await;
            let model = Model::from_parts(&w.bytes, w.extra.as_deref())
                .map_err(|e| JsValue::from_str(&format!("{}: {e}", w.name)))?;
            let plan = Plan::from_model(model, &shape)
                .map_err(|e| JsValue::from_str(&format!("{}: {e}", w.name)))?;
            gpu_nn::GpuRunner::new(card.clone(), &plan)
                .map(Some)
                .map_err(|e| JsValue::from_str(&card.explain(format!("WebGPU network: {e}"))))
        };
        #[cfg(not(feature = "gpu"))]
        let gpu_part = async {
            if gpu {
                Err(JsValue::from_str("this build has no WebGPU"))
            } else {
                Ok(None::<()>)
            }
        };
        let (c, g) = join(cpu_part, gpu_part).await;
        let (c, g) = match (c, g) {
            (Ok(c), Ok(g)) => (c, g),
            (c, g) => {
                // one place failed: do not leave the other one holding a copy
                if let (Ok(Some(id)), Some(r)) = (&c, cpu_worker::remote()) {
                    r.drop_net(*id);
                }
                return Err(g.err().or(c.err()).expect("one of the two failed"));
            }
        };
        #[cfg(not(feature = "gpu"))]
        let _ = g;
        let net = Arc::new(Net {
            #[cfg(feature = "gpu")]
            gpu: g,
            cpu: c,
            remote: None,
            ms: Default::default(),
            runs: Default::default(),
            last_ms: Default::default(),
            passes: Default::default(),
            overflow: Default::default(),
            input_len,
        });
        if gpu && cpu {
            Arc::downgrade(&net).test_in_background();
        }
        Ok(net)
    }

    /// A network that runs on the remote server (Compute = Remote): nothing is downloaded, built or scheduled here.
    pub(crate) fn remote(spec: crate::remote::Spec, shape: Vec<usize>) -> Arc<Net> {
        Arc::new(Net {
            #[cfg(feature = "gpu")]
            gpu: None,
            cpu: None,
            remote: Some((spec, Default::default())),
            ms: Default::default(),
            runs: Default::default(),
            last_ms: Default::default(),
            passes: Default::default(),
            overflow: Default::default(),
            input_len: shape.iter().product(),
        })
    }

    pub(crate) fn is_remote(&self) -> bool {
        self.remote.is_some()
    }

    /// A depth pass on the server: metres per pixel, `size` x `size`.
    async fn remote_depth(&self, input: &[f32]) -> Result<Vec<f32>, JsValue> {
        let (spec, counters) = self.remote.as_ref().ok_or("this network is not remote")?;
        let reply = crate::remote::run(spec, counters, input).await?;
        let (side, map) = reply
            .depth
            .ok_or("the remote server answered without a depth map")?;
        if side != spec.w || map.len() != spec.w * spec.h {
            return Err(format!(
                "the remote server answered a depth map of side {side}, {} was expected",
                spec.w
            )
            .into());
        }
        Ok(map
            .iter()
            .map(|&v| f32::from(v) / birdseye_core::wire::DEPTH_UNIT)
            .collect())
    }

    /// A segmentation pass on the server: the class of every pixel at a quarter of the input size.
    pub(crate) async fn remote_labels(&self, input: &[f32]) -> Result<Vec<u8>, JsValue> {
        let (spec, counters) = self.remote.as_ref().ok_or("this network is not remote")?;
        let reply = crate::remote::run(spec, counters, input).await?;
        let (ow, oh, labels) = reply
            .seg
            .ok_or("the remote server answered without a class map")?;
        if (ow, oh) != (spec.w / 4, spec.h / 4) || labels.len() != ow * oh {
            return Err(format!(
                "the remote server answered a class map of {ow} x {oh}, {} x {} was expected",
                spec.w / 4,
                spec.h / 4
            )
            .into());
        }
        if let Some(c) = labels.iter().find(|&&c| c >= 19) {
            return Err(
                format!("the remote server answered class {c}, the classes are 0 to 18").into(),
            );
        }
        Ok(labels)
    }

    fn has(&self, p: Place) -> bool {
        match p {
            Place::Cpu => self.cpu.is_some(),
            Place::Gpu => {
                #[cfg(feature = "gpu")]
                return self.gpu.is_some();
                #[cfg(not(feature = "gpu"))]
                false
            }
        }
    }

    /// The default place: the card when this network has one, else the CPU worker.
    fn default_place(&self) -> Place {
        if self.has(Place::Gpu) {
            Place::Gpu
        } else {
            Place::Cpu
        }
    }

    /// The places a pass may use right now (the card is not one while the trainer has it).
    fn usable(&self, p: Place) -> bool {
        // a card the browser took away is not a place until it is started again (the icon and the status line say so)
        self.has(p) && !(p == Place::Gpu && (crate::clean::gpu_reserved() || card_lost().is_some()))
    }

    fn known(&self, p: Place) -> Option<f64> {
        (self.runs[p.ix()].load(Relaxed) >= MEASURED)
            .then(|| f64::from_bits(self.ms[p.ix()].load(Relaxed)))
    }

    /// Where the next pass goes, by the rules at the top of this file (the rule itself is `birdseye_core::sched::pick_other`, unit tested).
    pub(crate) fn place(&self) -> Place {
        let def = self.default_place();
        let alt = def.other();
        let state = |p: Place| birdseye_core::sched::PlaceState {
            usable: self.usable(p),
            known_ms: self.known(p),
            wait_ms: wait_ms(p),
        };
        if birdseye_core::sched::pick_other(state(def), state(alt), MARGIN) {
            alt
        } else {
            def
        }
    }

    /// Statistics: what each place measured, where passes go now and how often the default was left.
    pub(crate) fn describe(&self) -> String {
        if let Some((spec, counters)) = &self.remote {
            return crate::remote::describe(spec, counters);
        }
        let t = |p: Place| {
            self.known(p)
                .map_or("not measured".to_string(), |ms| format!("{ms:.0} ms"))
        };
        let (n_cpu, n_gpu) = (
            self.passes[Place::Cpu.ix()].load(Relaxed),
            self.passes[Place::Gpu.ix()].load(Relaxed),
        );
        match (self.has(Place::Gpu), self.has(Place::Cpu)) {
            (true, true) => format!(
                "default GPU · GPU {} · CPU {} · {} · passes: {n_gpu} on the GPU, {n_cpu} on the CPU ({} left the default because it was busy or slower)",
                t(Place::Gpu),
                t(Place::Cpu),
                if crate::clean::gpu_reserved() {
                    "card reserved for training: CPU".to_string()
                } else {
                    format!("next pass goes to the {}", self.place().name())
                },
                self.overflow.load(Relaxed)
            ),
            (true, false) => format!("GPU only · {} · {n_gpu} passes", t(Place::Gpu)),
            _ => format!(
                "CPU only ({} threads) · {} · {n_cpu} passes",
                cpu_worker::threads(),
                t(Place::Cpu)
            ),
        }
    }

    /// Time of one pass on a made-up picture (the second of two: the first compiles the card's shaders), through the scheduler like a real pass.
    pub(crate) async fn bench_ms(self: &Arc<Self>) -> Result<f64, JsValue> {
        let mut last = 0.0;
        for _ in 0..2 {
            let t = now();
            let input = vec![0.1; self.input_len];
            match &self.remote {
                Some((spec, _)) if spec.kind == birdseye_core::fsdp::Kind::Seg => {
                    self.remote_labels(&input).await?;
                }
                _ => {
                    self.run(input).await?;
                }
            }
            last = now() - t;
        }
        Ok(last)
    }

    fn record(&self, p: Place, ms: f64) {
        self.last_ms[p.ix()].store(now().to_bits(), Relaxed);
        let n = self.runs[p.ix()].fetch_add(1, Relaxed);
        let mean = f64::from_bits(self.ms[p.ix()].load(Relaxed));
        let new = match n {
            0 => return,
            1 => ms,
            _ => mean * 0.8 + ms * 0.2,
        };
        self.ms[p.ix()].store(new.to_bits(), Relaxed);
    }

    /// One forward pass on a flat NCHW input, on the place the scheduler picks when the pass starts. Passes of different networks that
    /// pick different places run at the same time.
    pub(crate) async fn run(self: &Arc<Self>, input: Vec<f32>) -> Result<Vec<f32>, JsValue> {
        if let Some((spec, _)) = &self.remote {
            return match spec.kind {
                birdseye_core::fsdp::Kind::Depth => self.remote_depth(&input).await,
                birdseye_core::fsdp::Kind::Seg => {
                    Err("a remote segmentation pass answers classes: use remote_labels".into())
                }
            };
        }
        let p = self.acquire().await;
        let def = self.default_place();
        self.passes[p.ix()].fetch_add(1, Relaxed);
        if p != def {
            self.overflow.fetch_add(1, Relaxed);
        }
        let r = self.run_on(p, &input).await;
        release(p);
        r
    }

    /// Picks the place and waits until it is free (looking again every few ms: the choice can change while waiting).
    async fn acquire(&self) -> Place {
        loop {
            let p = self.place();
            if !busy(p) {
                take(p, self.known(p).unwrap_or(UNKNOWN_MS));
                return p;
            }
            sleep(4).await;
        }
    }

    /// A timed pass on `p` (the caller holds the place).
    async fn run_on(self: &Arc<Self>, p: Place, input: &[f32]) -> Result<Vec<f32>, JsValue> {
        let t0 = now();
        let r = match p {
            Place::Cpu => match (self.cpu, cpu_worker::remote()) {
                (Some(id), Some(r)) => r.run(id, input).await,
                _ => Err(JsValue::from_str("the CPU worker is not running")),
            },
            Place::Gpu => {
                #[cfg(feature = "gpu")]
                {
                    match &self.gpu {
                        Some(g) => g.run(input).await.map_err(|e| JsValue::from_str(&e)),
                        None => Err(JsValue::from_str("this network is not on the card")),
                    }
                }
                #[cfg(not(feature = "gpu"))]
                Err(JsValue::from_str("this build has no WebGPU"))
            }
        };
        if r.is_ok() {
            self.record(p, now() - t0);
        }
        r
    }
}

/// The background test (needs both places): times a place that has no time yet, or none for five minutes, with a made-up picture, but only
/// while that place is free and not reserved. One task per place, so the card's slow first passes do not hold up the CPU's test. It holds
/// only a weak reference: a network that was replaced ends its tests.
trait Test {
    fn test_in_background(self);
}

impl Test for Weak<Net> {
    fn test_in_background(self) {
        for p in [Place::Gpu, Place::Cpu] {
            let weak = self.clone();
            wasm_bindgen_futures::spawn_local(async move {
                loop {
                    sleep(1500).await;
                    let Some(net) = weak.upgrade() else { return };
                    let last = f64::from_bits(net.last_ms[p.ix()].load(Relaxed));
                    let stale =
                        net.runs[p.ix()].load(Relaxed) < MEASURED || now() - last > RENEW_MS;
                    if !stale || busy(p) || !net.usable(p) {
                        continue;
                    }
                    take(p, net.known(p).unwrap_or(UNKNOWN_MS));
                    let input: Vec<f32> = (0..net.input_len)
                        .map(|i| ((i % 251) as f32 / 251.0 - 0.5) * 2.0)
                        .collect();
                    let r = net.run_on(p, &input).await;
                    release(p);
                    if let Err(e) = r {
                        let m = format!(
                            "Background test of a network on the {} failed: {}",
                            p.name(),
                            crate::err_text(&e)
                        );
                        crate::out(&m);
                        crate::status(&m, true);
                        return; // shown once; this place's test of this network ends
                    }
                }
            });
        }
    }
}
