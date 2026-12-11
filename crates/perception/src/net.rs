//! A network of the page: an ONNX file (`fsd_nn`), planned for one input size, run by the CPU operators or on the graphics card
//! (`gpu_nn`). Depth and segmentation both use it. The choice of the backend is the user's (setting Compute) and is never changed here:
//! a card that cannot be started is an error, not a reason to run on the CPU.
use crate::*;
use fsd_nn::onnx::Model;
use fsd_nn::plan::Plan;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::Arc;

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
    fn from_u8(v: u8) -> Place {
        if v == 0 {
            Place::Cpu
        } else {
            Place::Gpu
        }
    }
    pub(crate) fn name(self) -> &'static str {
        match self {
            Place::Cpu => "CPU",
            Place::Gpu => "GPU",
        }
    }
}

/// A network of the page. In the build with WebGPU (Compute = WebGPU) it can run on the card AND on the CPU, and each pass goes where
/// `place` says; in the CPU build there is only the CPU.
pub(crate) struct Net {
    cpu: Arc<Plan>,
    #[cfg(feature = "gpu")]
    gpu: Option<gpu_nn::GpuRunner>,
    /// a pass is running (one at a time: the card's buffers and the page's thread are shared)
    busy: AtomicBool,
    /// mean time of a pass on each place in ms (CPU, GPU), from real passes and from the background test; passes counted, the first of each is
    /// not averaged (the card compiles its shaders on it)
    ms: [AtomicU64; 2],
    runs: [AtomicU32; 2],
    /// where the last pass was decided to go, and the pick made of the measurements
    last: AtomicU8,
    pick: AtomicU8,
    input_len: usize,
}

#[cfg(feature = "gpu")]
thread_local! {
    /// The graphics card, started once per page and shared by every network.
    static CARD: RefCell<Option<Arc<gpu_nn::Gpu>>> = const { RefCell::new(None) };
}

/// The started graphics card (the first caller starts it).
#[cfg(feature = "gpu")]
pub(crate) async fn card() -> Result<Arc<gpu_nn::Gpu>, JsValue> {
    if let Some(c) = CARD.with(|c| c.borrow().clone()) {
        return Ok(c);
    }
    let g = Arc::new(
        gpu_nn::Gpu::start()
            .await
            .map_err(|e| JsValue::from_str(&format!("WebGPU could not start: {e}")))?,
    );
    CARD.with(|c| *c.borrow_mut() = Some(g.clone()));
    Ok(g)
}

/// The ONNX file `name` from the page's package directory (kept in this browser, see `fetch_weights`), parsed.
pub(crate) async fn fetch_model(name: &str) -> Result<Arc<Model>, JsValue> {
    let bytes = fetch_weights(&format!("pkg-perception/{name}")).await?;
    // let the page repaint before the long, blocking step
    sleep(30).await;
    Model::from_bytes(&bytes)
        .map(Arc::new)
        .map_err(|e| JsValue::from_str(&format!("{name}: {e}")))
}

/// Plans a model for an input shape. The planner computes the constant parts of the graph with the same operators the network runs, and in
/// the threaded build those split their work over the pool, which the page's own thread must not wait for: there the plan is made on a pool
/// thread.
pub(crate) async fn plan(
    model: Arc<Model>,
    shape: Vec<usize>,
    own_weights: bool,
) -> Result<Plan, JsValue> {
    let make = move || match Arc::try_unwrap(model) {
        Ok(m) if own_weights => Plan::from_model(m, &shape),
        Ok(m) => Plan::new(&m, &shape),
        Err(shared) => Plan::new(&shared, &shape),
    };
    #[cfg(feature = "threads")]
    let planned = off_main(make).await;
    #[cfg(not(feature = "threads"))]
    let planned = make();
    planned.map_err(|e| JsValue::from_str(&e))
}

/// A pass is timed on a place after this many runs there (the first one is dropped).
const MEASURED: u32 = 2;
/// The other place must be this much faster before a network moves (no flapping on noise).
const MARGIN: f64 = 0.8;

impl Net {
    /// Builds the network. `gpu`: the build has WebGPU and the user chose it (Compute): the weights are uploaded to the card AND kept for the
    /// CPU, so the page can run a pass on either side (memory: the weights twice).
    pub(crate) async fn new(plan: Plan, gpu: bool) -> Result<Arc<Net>, JsValue> {
        let input_len = plan.value_shapes[0].iter().product();
        #[cfg(feature = "gpu")]
        let runner =
            if gpu {
                let card = card().await?;
                Some(gpu_nn::GpuRunner::new(card.clone(), &plan).map_err(|e| {
                    JsValue::from_str(&card.explain(format!("WebGPU network: {e}")))
                })?)
            } else {
                None
            };
        #[cfg(not(feature = "gpu"))]
        if gpu {
            return Err(JsValue::from_str(
                "this build has no WebGPU (it is the multi-threaded CPU build)",
            ));
        }
        let first = if gpu { Place::Gpu } else { Place::Cpu };
        let net = Arc::new(Net {
            cpu: Arc::new(plan),
            #[cfg(feature = "gpu")]
            gpu: runner,
            busy: Default::default(),
            ms: Default::default(),
            runs: Default::default(),
            last: AtomicU8::new(first as u8),
            pick: AtomicU8::new(first as u8),
            input_len,
        });
        if gpu {
            net.clone().test_in_background();
        }
        Ok(net)
    }

    fn has_gpu(&self) -> bool {
        #[cfg(feature = "gpu")]
        return self.gpu.is_some();
        #[cfg(not(feature = "gpu"))]
        false
    }

    fn known(&self, p: Place) -> Option<f64> {
        (self.runs[p.ix()].load(Relaxed) >= MEASURED)
            .then(|| f64::from_bits(self.ms[p.ix()].load(Relaxed)))
    }

    /// Where the next pass goes. The rules, in this order:
    /// 1. no card in this build or this network: the CPU;
    /// 2. the card is reserved for training (`learn::gpu_reserved`): the CPU, so the trainer has the whole card;
    /// 3. both places measured: the faster one (the other must be 20 % faster to take over from the one used so far);
    /// 4. not measured yet: the card, as chosen with Compute = WebGPU, until the background test has timed both.
    pub(crate) fn place(&self) -> Place {
        if !self.has_gpu() {
            return Place::Cpu;
        }
        if crate::learn::gpu_reserved() {
            return Place::Cpu;
        }
        if let (Some(c), Some(g)) = (self.known(Place::Cpu), self.known(Place::Gpu)) {
            let now = Place::from_u8(self.pick.load(Relaxed));
            let (mine, other) = if now == Place::Cpu { (c, g) } else { (g, c) };
            if other < mine * MARGIN {
                self.pick.store(
                    if now == Place::Cpu {
                        Place::Gpu
                    } else {
                        Place::Cpu
                    } as u8,
                    Relaxed,
                );
            }
        }
        Place::from_u8(self.pick.load(Relaxed))
    }

    /// One line for the statistics: the times on each place and where passes go now.
    pub(crate) fn describe(&self) -> String {
        let t = |p: Place| {
            self.known(p)
                .map_or("not measured".to_string(), |ms| format!("{ms:.0} ms"))
        };
        if !self.has_gpu() {
            return format!("CPU only · {}", t(Place::Cpu));
        }
        format!(
            "last pass on {} · GPU {} · CPU {} · {}",
            Place::from_u8(self.last.load(Relaxed)).name(),
            t(Place::Gpu),
            t(Place::Cpu),
            if crate::learn::gpu_reserved() {
                "card reserved for training: CPU".to_string()
            } else {
                format!("goes to {}", self.place().name())
            }
        )
    }

    fn record(&self, p: Place, ms: f64) {
        let n = self.runs[p.ix()].fetch_add(1, Relaxed);
        let mean = f64::from_bits(self.ms[p.ix()].load(Relaxed));
        let new = match n {
            0 => return,
            1 => ms,
            _ => mean * 0.8 + ms * 0.2,
        };
        self.ms[p.ix()].store(new.to_bits(), Relaxed);
    }

    /// One forward pass on a flat NCHW input, where `place` says. In the threaded build the CPU pass runs on a pool thread, the page goes on
    /// meanwhile; in the build with WebGPU it blocks the page for its duration.
    pub(crate) async fn run(self: &Arc<Self>, input: Vec<f32>) -> Result<Vec<f32>, JsValue> {
        self.lock().await;
        let p = self.place();
        let r = self.run_on(p, input).await;
        self.busy.store(false, Relaxed);
        r
    }

    async fn lock(&self) {
        while self.busy.swap(true, Relaxed) {
            sleep(5).await;
        }
    }

    /// A timed pass on `p` (the caller holds the lock).
    async fn run_on(self: &Arc<Self>, p: Place, input: Vec<f32>) -> Result<Vec<f32>, JsValue> {
        let t0 = now();
        let r = match p {
            Place::Cpu => {
                #[cfg(feature = "threads")]
                {
                    let plan = self.cpu.clone();
                    off_main(move || plan.run(&input).and_then(|t| t.into_floats()))
                        .await
                        .map_err(|e| JsValue::from_str(&e))
                }
                #[cfg(not(feature = "threads"))]
                {
                    self.cpu
                        .run(&input)
                        .and_then(|t| t.into_floats())
                        .map_err(|e| JsValue::from_str(&e))
                }
            }
            Place::Gpu => {
                #[cfg(feature = "gpu")]
                {
                    match &self.gpu {
                        Some(g) => g.run(&input).await.map_err(|e| JsValue::from_str(&e)),
                        None => Err(JsValue::from_str("this network is not on the card")),
                    }
                }
                #[cfg(not(feature = "gpu"))]
                Err(JsValue::from_str("this build has no WebGPU"))
            }
        };
        if r.is_ok() {
            self.last.store(p as u8, Relaxed);
            self.record(p, now() - t0);
        }
        r
    }

    /// The background test (Compute = WebGPU only): times the place that real passes have not measured yet, with a made-up picture, so
    /// "what is faster here" is known without anyone running a clip. It waits for a quiet moment (the card is not reserved for training and no
    /// pass is running) and an error is shown like any other, never swallowed. A CPU pass in this build blocks the page for its duration,
    /// which is why it runs once per network and not continuously.
    fn test_in_background(self: Arc<Self>) {
        wasm_bindgen_futures::spawn_local(async move {
            for p in [Place::Gpu, Place::Cpu] {
                while self.runs[p.ix()].load(Relaxed) < MEASURED {
                    while crate::learn::gpu_reserved() || self.busy.load(Relaxed) {
                        sleep(500).await;
                    }
                    self.lock().await;
                    let input: Vec<f32> = (0..self.input_len)
                        .map(|i| ((i % 251) as f32 / 251.0 - 0.5) * 2.0)
                        .collect();
                    let r = self.run_on(p, input).await;
                    self.busy.store(false, Relaxed);
                    if let Err(e) = r {
                        let m = format!(
                            "Background test of a network on the {} failed: {}",
                            p.name(),
                            crate::err_text(&e)
                        );
                        crate::out(&m);
                        crate::status(&m, true);
                        break;
                    }
                    // the page gets a turn between two passes
                    sleep(50).await;
                }
            }
        });
    }
}
