//! Training the cleaning network on this machine (`FSD_TRAIN_DIR` must be set; without it the routes answer that training is off).
//!
//! The page sends its training pairs (`hmmly_wire::pair`, lossless); a background thread takes batches from them and trains the
//! network with `birdseye_core::cleantrain`, the same code the page trains with. The weights are written to `FSD_TRAIN_DIR` every
//! `SAVE_EVERY` steps and when training stops or a model is put, and read back at the next start. The pairs themselves are NOT kept on
//! disk: after a restart the page sends them again.
//!
//! Where the steps run is `FSD_TRAIN_DEVICE`: `gpu` (the default; the hand-written kernels of `fsd-gputrain`, the same the page uses, through
//! Vulkan), `cuda` (the same kernels in CUDA C, `fsd-cudatrain`) or `cpu` (`convnet::fast`, all cores through rayon). `gpu` or `cuda` on
//! a machine without that card stops the start with the reason: it never trains on the CPU instead.
use birdseye_core::cleantrain::{self, Net, BATCH_SEED, LR};
use fsd_cudatrain::{Cuda, CudaNet};
use fsd_gputrain::GpuNet;
use hmmly_pairs::{self as pairs, Pairs};
use hmmly_pseudorandom::PseudoRandom;
use hmmly_wire::pair;
use std::future::Future;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

/// Where the training steps run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Device {
    Cpu,
    /// Vulkan through wgpu
    Gpu,
    /// CUDA
    Cuda,
}

impl Device {
    /// `FSD_TRAIN_DEVICE`: unset means the graphics card (Vulkan); anything but `gpu`, `cuda` and `cpu` is an error.
    pub fn from_setting(v: Option<&str>) -> Result<Self, String> {
        match v.map(str::trim).filter(|v| !v.is_empty()) {
            None | Some("gpu") => Ok(Self::Gpu),
            Some("cuda") => Ok(Self::Cuda),
            Some("cpu") => Ok(Self::Cpu),
            Some(o) => Err(format!("FSD_TRAIN_DEVICE '{o}': use gpu, cuda or cpu")),
        }
    }

    /// The steps run on a card.
    pub fn on_card(self) -> bool {
        self != Self::Cpu
    }
}

/// The card the steps run on: the same calls for both kinds.
enum Card {
    Vulkan(Box<GpuNet>),
    Cuda(Box<CudaNet<Cuda>>),
}

impl Card {
    fn new(
        device: Device,
        layers: &[birdseye_core::convnet::Layer],
        start: &[f32],
    ) -> Result<Self, String> {
        let (b, p) = (pairs::BATCH, pairs::PATCH);
        match device {
            Device::Gpu => {
                block_on(GpuNet::new(layers, b, p, start)).map(|g| Self::Vulkan(Box::new(g)))
            }
            Device::Cuda => CudaNet::on_card(layers, b, p, start).map(|g| Self::Cuda(Box::new(g))),
            Device::Cpu => Err("the CPU is not a card".into()),
        }
    }
    fn adapter(&self) -> String {
        match self {
            Self::Vulkan(g) => g.adapter.clone(),
            Self::Cuda(g) => g.adapter().to_string(),
        }
    }
    fn step(
        &mut self,
        data: (&[f32], &[f32], &[f32]),
        kind: birdseye_core::convnet::Loss,
        lr: f32,
    ) -> Result<f32, String> {
        match self {
            Self::Vulkan(g) => block_on(g.step(data, kind, lr)),
            Self::Cuda(g) => g.step(data, kind, lr),
        }
    }
    fn weights(&self) -> Result<Vec<f32>, String> {
        match self {
            Self::Vulkan(g) => block_on(g.weights()),
            Self::Cuda(g) => g.weights(),
        }
    }
}

/// Runs a future that only waits for the card (the native card calls back while it is polled, so this finishes).
fn block_on<T>(f: impl Future<Output = T>) -> T {
    let mut f = std::pin::pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// Steps between the card's weights being copied back into the network (what saving and `GET weights` read).
const PULL_EVERY: u64 = 25;

const FILE: &str = "cleaning-network.fsdclean";
/// Steps between writes of the weights, and between held-out scores.
const SAVE_EVERY: u64 = 500;
const SCORE_EVERY: u64 = 200;

#[derive(Default, Clone)]
pub struct Stats {
    pub running: bool,
    pub loss: f32,
    pub ms_step: f64,
    pub report: String,
    pub note: String,
    /// pairs received since the server started
    pub received: u64,
    pub saved: String,
}

pub struct Trainer {
    dir: PathBuf,
    pairs: Mutex<Pairs>,
    net: Mutex<Net>,
    stats: Mutex<Stats>,
    run: AtomicBool,
    quit: AtomicBool,
    device: Device,
    /// the card holds newer weights than `net` until the thread has copied them back
    card_busy: AtomicBool,
    /// the card's name, for the status
    adapter: Mutex<String>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // a panic in the training thread must not make every later request panic as well: the data is plain numbers
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub struct Status {
    pub stats: Stats,
    pub steps: u64,
    pub pairs: usize,
    pub held_out: usize,
    pub trainable: usize,
    pub ring_mb: f64,
    pub dir: String,
}

impl Trainer {
    /// Opens the folder, loads the saved network (a file that is there but is not a usable network stops the start), starts the thread.
    pub fn open(dir: PathBuf, ring_mb: usize, device: Device) -> Result<Arc<Self>, String> {
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("FSD_TRAIN_DIR {}: cannot create it: {e}", dir.display()))?;
        let path = dir.join(FILE);
        let (net, saved) = if path.exists() {
            let b = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let n = Net::from_bytes(&b).map_err(|e| format!("{}: {e}", path.display()))?;
            let s = format!("loaded {} (step {})", path.display(), n.steps);
            (n, s)
        } else {
            (
                Net::fresh(),
                "no saved network yet: starts from random weights".to_string(),
            )
        };
        let t = Arc::new(Self {
            dir,
            pairs: Mutex::new(Pairs::new(ring_mb.max(8) << 20)),
            net: Mutex::new(net),
            stats: Mutex::new(Stats {
                saved,
                ..Stats::default()
            }),
            run: AtomicBool::new(false),
            quit: AtomicBool::new(false),
            device,
            card_busy: AtomicBool::new(false),
            adapter: Mutex::new(String::new()),
        });
        if device.on_card() {
            // the card is asked for now, so a machine without one stops the start with the reason
            let n = lock(&t.net);
            let g = Card::new(device, &n.layers, &n.params).map_err(|e| {
                let name = if device == Device::Cuda { "cuda" } else { "gpu" };
                format!("FSD_TRAIN_DEVICE={name}: no card can train here: {e}. Set FSD_TRAIN_DEVICE=cpu to train on the CPU on purpose.")
            })?;
            *lock(&t.adapter) = g.adapter();
        }
        let worker = t.clone();
        std::thread::Builder::new()
            .name("cleaning-trainer".into())
            .spawn(move || worker.train_loop())
            .map_err(|e| format!("the training thread did not start: {e}"))?;
        Ok(t)
    }

    pub fn shutdown(&self) {
        self.quit.store(true, Relaxed);
    }

    /// Keeps the pairs of one request; the error names the pair that is wrong (nothing of a bad request is kept).
    pub fn add_pairs(&self, body: &[u8]) -> Result<usize, String> {
        let sent = pair::decode_all(body, cleantrain::PAIRS_PER_POST).map_err(|e| e.to_string())?;
        let n = sent.len();
        let mut p = lock(&self.pairs);
        // the decoder has already refused any size the ring does not take
        for q in sent {
            p.add(q).map_err(|e| e.to_string())?;
        }
        drop(p);
        lock(&self.stats).received += n as u64;
        Ok(n)
    }

    /// "gpu (adapter name)" or "cpu", for the status.
    pub fn device_text(&self) -> String {
        match self.device {
            Device::Cpu => "cpu".into(),
            Device::Gpu => format!("gpu ({})", lock(&self.adapter)),
            Device::Cuda => format!("cuda ({})", lock(&self.adapter)),
        }
    }

    pub fn set_running(&self, on: bool) {
        self.run.store(on, Relaxed);
        if !on {
            // the card's last weights are copied back by the thread before they are saved
            let t0 = Instant::now();
            while self.card_busy.load(Relaxed) && t0.elapsed() < Duration::from_secs(60) {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        let mut s = lock(&self.stats);
        s.running = on;
        if on {
            s.note.clear();
        } else {
            drop(s);
            self.save("stopped");
        }
    }

    pub fn status(&self) -> Status {
        let (pairs, held_out, trainable, bytes) = {
            let p = lock(&self.pairs);
            let (a, h, t) = p.counts();
            (a, h, t, p.bytes())
        };
        Status {
            stats: lock(&self.stats).clone(),
            steps: lock(&self.net).steps,
            pairs,
            held_out,
            trainable,
            ring_mb: bytes as f64 / 1e6,
            dir: self.dir.display().to_string(),
        }
    }

    /// The network file (what the page loads) and its step count.
    pub fn weights(&self) -> (Vec<u8>, u64) {
        let n = lock(&self.net);
        (n.to_bytes(), n.steps)
    }

    /// Replaces the network (a model the user loaded in the page). Refused while training runs: two writers would mix.
    pub fn put_weights(&self, bytes: &[u8]) -> Result<u64, String> {
        if self.run.load(Relaxed) {
            return Err("training is running: stop it before sending a model".into());
        }
        let n = Net::from_bytes(bytes)?;
        let steps = n.steps;
        *lock(&self.net) = n;
        self.save("a model was put");
        Ok(steps)
    }

    fn save(&self, why: &str) {
        let (bytes, steps) = self.weights();
        let tmp = self.dir.join(format!("{FILE}.part"));
        let result =
            std::fs::write(&tmp, &bytes).and_then(|_| std::fs::rename(&tmp, self.dir.join(FILE)));
        let mut s = lock(&self.stats);
        s.saved = match result {
            Ok(()) => format!(
                "saved step {steps} to {} ({why})",
                self.dir.join(FILE).display()
            ),
            // shown to the user through the status, never swallowed
            Err(e) => format!("THE NETWORK WAS NOT SAVED: {}: {e}", self.dir.display()),
        };
    }

    fn train_loop(self: Arc<Self>) {
        let mut rng = PseudoRandom::seed_from_u64(BATCH_SEED);
        let mut last_save = lock(&self.net).steps;
        while !self.quit.load(Relaxed) {
            if !self.run.load(Relaxed) {
                std::thread::sleep(Duration::from_millis(200));
                continue;
            }
            if self.device.on_card() {
                self.gpu_run(&mut rng, &mut last_save);
                continue;
            }
            let (net_cin, net_co) = {
                let n = lock(&self.net);
                (n.cin(), n.layers.last().map_or(3, |l| l.cout))
            };
            let batch = pairs::next_batch(&lock(&self.pairs), &mut rng, (net_cin, net_co));
            let batch = match batch {
                Ok(b) => b,
                Err(e) => {
                    self.fail(&format!("no training batch: {e}"));
                    continue;
                }
            };
            let Some(pairs::Batch {
                input: x,
                target: t,
                mask: m,
            }) = batch
            else {
                let (_, _, train) = lock(&self.pairs).counts();
                lock(&self.stats).note = format!(
                    "waiting for pairs: {train} of the {} needed for training have arrived",
                    pairs::MIN_TRAIN
                );
                std::thread::sleep(Duration::from_millis(500));
                continue;
            };
            let t0 = Instant::now();
            let (loss, steps) = {
                let mut n = lock(&self.net);
                let l = n.train_step((&x, &t, &m), LR);
                (l, n.steps)
            };
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            {
                let mut s = lock(&self.stats);
                s.note.clear();
                s.loss = if s.loss == 0.0 {
                    loss
                } else {
                    0.98 * s.loss + 0.02 * loss
                };
                s.ms_step = if s.ms_step == 0.0 {
                    ms
                } else {
                    0.95 * s.ms_step + 0.05 * ms
                };
            }
            if steps % SCORE_EVERY == 0 {
                let report = {
                    let n = lock(&self.net);
                    cleantrain::report(&lock(&self.pairs), &n)
                };
                lock(&self.stats).report = report;
            }
            if steps - last_save >= SAVE_EVERY {
                last_save = steps;
                self.save("every 500 steps");
            }
        }
    }

    /// One run of training on the card: from the moment training is switched on until it is switched off. The card starts from the
    /// network as it is now (Adam's moments start fresh, as when the page loads a model), and its weights are copied back every
    /// `PULL_EVERY` steps and at the end.
    fn gpu_run(&self, rng: &mut PseudoRandom, last_save: &mut u64) {
        let (layers, start, base) = {
            let n = lock(&self.net);
            (n.layers.clone(), n.params.clone(), n.steps)
        };
        let mut g = match Card::new(self.device, &layers, &start) {
            Ok(g) => g,
            Err(e) => {
                self.fail(&format!("the graphics card did not start: {e}"));
                return;
            }
        };
        self.card_busy.store(true, Relaxed);
        let mut done = 0u64;
        let cin = (layers[0].cin, layers.last().map_or(3, |l| l.cout));
        let kind = if pairs::is_diffusion(layers[0].cin) {
            birdseye_core::convnet::Loss::L2
        } else {
            birdseye_core::convnet::Loss::L1
        };
        while self.run.load(Relaxed) && !self.quit.load(Relaxed) {
            let batch = pairs::next_batch(&lock(&self.pairs), rng, cin);
            let batch = match batch {
                Ok(b) => b,
                Err(e) => {
                    self.fail(&format!("no training batch: {e}"));
                    break;
                }
            };
            let Some(pairs::Batch {
                input: x,
                target: t,
                mask: m,
            }) = batch
            else {
                let (_, _, train) = lock(&self.pairs).counts();
                lock(&self.stats).note = format!(
                    "waiting for pairs: {train} of the {} needed for training have arrived",
                    pairs::MIN_TRAIN
                );
                std::thread::sleep(Duration::from_millis(500));
                continue;
            };
            let t0 = Instant::now();
            let loss = match g.step((&x, &t, &m), kind, LR) {
                Ok(l) => l,
                Err(e) => {
                    self.fail(&format!("a training step on the card failed: {e}"));
                    break;
                }
            };
            done += 1;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            {
                let mut s = lock(&self.stats);
                s.note.clear();
                s.loss = if s.loss == 0.0 {
                    loss
                } else {
                    0.98 * s.loss + 0.02 * loss
                };
                s.ms_step = if s.ms_step == 0.0 {
                    ms
                } else {
                    0.95 * s.ms_step + 0.05 * ms
                };
            }
            let steps = base + done;
            if done.is_multiple_of(PULL_EVERY) {
                if !self.pull(&g, steps) {
                    break;
                }
                if steps.is_multiple_of(SCORE_EVERY)
                    || steps / SCORE_EVERY != (steps - PULL_EVERY) / SCORE_EVERY
                {
                    let report = {
                        let n = lock(&self.net);
                        cleantrain::report(&lock(&self.pairs), &n)
                    };
                    lock(&self.stats).report = report;
                }
                if steps - *last_save >= SAVE_EVERY {
                    *last_save = steps;
                    self.save("every 500 steps");
                }
            }
        }
        self.pull(&g, base + done);
        self.run.store(false, Relaxed);
        lock(&self.stats).running = false;
        self.card_busy.store(false, Relaxed);
    }

    /// Copies the card's weights into the network (and sets its step count).
    fn pull(&self, g: &Card, steps: u64) -> bool {
        match g.weights() {
            Ok(w) => {
                let mut n = lock(&self.net);
                n.params = w;
                n.steps = steps;
                true
            }
            Err(e) => {
                self.fail(&format!(
                    "reading the weights back from the card failed: {e}"
                ));
                false
            }
        }
    }

    /// Training stops and says why; it does not continue on the CPU.
    fn fail(&self, why: &str) {
        let mut s = lock(&self.stats);
        s.note = format!("TRAINING STOPPED: {why}");
        s.running = false;
        drop(s);
        self.run.store(false, Relaxed);
    }
}
