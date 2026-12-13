//! Training the cleaning network on this machine (`FSD_TRAIN_DIR` must be set; without it the routes answer that training is off).
//!
//! The page sends its training pairs (`birdseye_core::cleanwire`, lossless); a background thread takes batches from them and trains the
//! network with `birdseye_core::cleantrain`, the same code the page trains with. The weights are written to `FSD_TRAIN_DIR` every
//! `SAVE_EVERY` steps and when training stops or a model is put, and read back at the next start. The pairs themselves are NOT kept on
//! disk: after a restart the page sends them again.
//!
//! This is the CPU trainer (`convnet::fast`, all cores through rayon). The graphics card does not train: the page's WebGPU kernels
//! (`gpu_train.rs`) are not ported to a native device, so a card only serves the depth and segmentation passes.
use birdseye_core::cleantrain::{self, Net, Pairs, LR, RNG_START};
use birdseye_core::cleanwire;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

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
    pub fn open(dir: PathBuf, ring_mb: usize) -> Result<Arc<Self>, String> {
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
        });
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
        let pairs = cleanwire::decode_all(body)?;
        let n = pairs.len();
        let mut p = lock(&self.pairs);
        for q in pairs {
            p.add((q.w, q.h), &q.render, &q.depth, &q.truth, q.far);
        }
        drop(p);
        lock(&self.stats).received += n as u64;
        Ok(n)
    }

    pub fn set_running(&self, on: bool) {
        self.run.store(on, Relaxed);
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
            (a, h, t, p.bytes)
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
        let mut rng = RNG_START;
        let mut last_save = lock(&self.net).steps;
        while !self.quit.load(Relaxed) {
            if !self.run.load(Relaxed) {
                std::thread::sleep(Duration::from_millis(200));
                continue;
            }
            let net_cin = lock(&self.net).cin();
            let batch = cleantrain::next_batch(&lock(&self.pairs), &mut rng, net_cin);
            let Some((x, t, m)) = batch else {
                let (_, _, train) = lock(&self.pairs).counts();
                lock(&self.stats).note = format!(
                    "waiting for pairs: {train} of the {} needed for training have arrived",
                    cleantrain::MIN_TRAIN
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
}
