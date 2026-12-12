//! One picture in, depth and classes out: decoding, the network input, the networks on the chosen backend, the answer.
use crate::backend::{Backend, Runner};
use crate::models::{self, Depth, Seg};
use birdseye_core::wire::{self, Reply};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{Mutex, Semaphore};

/// What went wrong, as the client has to hear it: its own request (400) or the server (500).
#[derive(Debug)]
pub enum Fault {
    Request(String),
    Server(String),
}

impl Fault {
    pub fn text(&self) -> &str {
        match self {
            Fault::Request(s) | Fault::Server(s) => s,
        }
    }
}

pub struct Service {
    pub backend: Arc<dyn Backend>,
    dir: PathBuf,
    runners: Mutex<HashMap<String, Arc<dyn Runner>>>,
    /// how many pictures run at once (a card works best on one at a time)
    slots: Semaphore,
}

impl Service {
    pub fn new(backend: Box<dyn Backend>, dir: PathBuf, concurrency: usize) -> Self {
        Self {
            backend: Arc::from(backend),
            dir,
            runners: Mutex::new(HashMap::new()),
            slots: Semaphore::new(concurrency.max(1)),
        }
    }

    /// The networks that are built so far.
    pub async fn loaded(&self) -> Vec<String> {
        let mut k: Vec<String> = self.runners.lock().await.keys().cloned().collect();
        k.sort();
        k
    }

    async fn runner(
        &self,
        key: &str,
        spec: impl FnOnce(&std::path::Path) -> Result<crate::backend::NetSpec, String> + Send + 'static,
    ) -> Result<Arc<dyn Runner>, Fault> {
        // loads are serialised: two pictures asking for the same network build it once
        let mut map = self.runners.lock().await;
        if let Some(r) = map.get(key) {
            return Ok(r.clone());
        }
        let (backend, dir) = (self.backend.clone(), self.dir.clone());
        let built = tokio::task::spawn_blocking(move || {
            let spec = spec(&dir)?;
            backend.prepare(&spec)
        })
        .await
        .map_err(|e| Fault::Server(format!("building {key} panicked: {e}")))?
        .map_err(Fault::Server)?;
        let r: Arc<dyn Runner> = Arc::from(built);
        map.insert(key.to_string(), r.clone());
        Ok(r)
    }

    /// Builds a network ahead of the first picture (so a card that does not start shows at start, not at the first request).
    pub async fn preload_depth(&self, d: &Depth) -> Result<(), Fault> {
        let d2 = d.clone();
        self.runner(&d.key(), move |dir| models::depth_spec(dir, &d2))
            .await
            .map(|_| ())
    }

    pub async fn preload_seg(&self, s: Seg) -> Result<(), Fault> {
        self.runner(&s.key(), move |dir| models::seg_spec(dir, s))
            .await
            .map(|_| ())
    }

    /// The answer for one JPEG picture.
    pub async fn infer(
        &self,
        jpeg: Vec<u8>,
        depth: Option<Depth>,
        seg: Option<Seg>,
    ) -> Result<Vec<u8>, Fault> {
        if depth.is_none() && seg.is_none() {
            return Err(Fault::Request(
                "ask for something: ?depth=outdoor-small-266 and/or ?seg=192x384".into(),
            ));
        }
        let dr = match &depth {
            Some(d) => {
                let d2 = d.clone();
                Some(
                    self.runner(&d.key(), move |dir| models::depth_spec(dir, &d2))
                        .await?,
                )
            }
            None => None,
        };
        let sr = match seg {
            Some(s) => Some(
                self.runner(&s.key(), move |dir| models::seg_spec(dir, s))
                    .await?,
            ),
            None => None,
        };
        let _slot = self
            .slots
            .acquire()
            .await
            .map_err(|_| Fault::Server("the server is shutting down".into()))?;
        tokio::task::spawn_blocking(move || run(&jpeg, depth, dr, seg, sr))
            .await
            .map_err(|e| Fault::Server(format!("the picture's run panicked: {e}")))?
    }
}

fn decode_jpeg(jpeg: &[u8]) -> Result<(usize, usize, Vec<u8>), Fault> {
    let mut d = zune_jpeg::JpegDecoder::new(zune_jpeg::zune_core::bytestream::ZCursor::new(jpeg));
    let rgb = d
        .decode()
        .map_err(|e| Fault::Request(format!("the body is not a JPEG picture: {e:?}")))?;
    let (w, h) = d
        .dimensions()
        .ok_or_else(|| Fault::Request("the JPEG has no size".into()))?;
    if rgb.len() != w * h * 3 {
        return Err(Fault::Request(format!(
            "the JPEG decoded to {} bytes for {w} x {h} pixels (RGB expected)",
            rgb.len()
        )));
    }
    let mut rgba = Vec::with_capacity(w * h * 4);
    for p in rgb.as_chunks::<3>().0 {
        rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
    }
    Ok((w, h, rgba))
}

fn ms(t: Instant) -> f32 {
    t.elapsed().as_secs_f32() * 1000.0
}

fn run(
    jpeg: &[u8],
    depth: Option<Depth>,
    dr: Option<Arc<dyn Runner>>,
    seg: Option<Seg>,
    sr: Option<Arc<dyn Runner>>,
) -> Result<Vec<u8>, Fault> {
    let t = Instant::now();
    let (w, h, rgba) = decode_jpeg(jpeg)?;
    let mut reply = Reply {
        ms_decode: ms(t),
        ..Reply::default()
    };
    if let (Some(d), Some(r)) = (depth, dr) {
        let t = Instant::now();
        let input = birdseye_core::resize::imagenet_planar(w, h, &rgba, d.size, d.size);
        let out = r.run(&input).map_err(Fault::Server)?;
        if out.data.len() != d.size * d.size {
            return Err(Fault::Server(format!(
                "the depth network answered {:?} ({} values), {} were expected",
                out.shape,
                out.data.len(),
                d.size * d.size
            )));
        }
        reply.depth = Some((
            d.size,
            out.data.iter().map(|&m| wire::quantise(m)).collect(),
        ));
        reply.ms_depth = ms(t);
    }
    if let (Some(s), Some(r)) = (seg, sr) {
        let t = Instant::now();
        let input = birdseye_core::resize::imagenet_planar(w, h, &rgba, s.w, s.h);
        let out = r.run(&input).map_err(Fault::Server)?;
        let [_, classes, oh, ow] = out.shape[..] else {
            return Err(Fault::Server(format!(
                "the segmentation network answered {:?}, [1, classes, h, w] was expected",
                out.shape
            )));
        };
        let n = oh * ow;
        let mut label = vec![0u8; n];
        for (i, l) in label.iter_mut().enumerate() {
            let mut best = (f32::MIN, 0usize);
            for c in 0..classes {
                let v = out.data[c * n + i];
                if v > best.0 {
                    best = (v, c);
                }
            }
            *l = best.1 as u8;
        }
        reply.seg = Some((ow, oh, label));
        reply.ms_seg = ms(t);
    }
    wire::encode(&reply).map_err(Fault::Server)
}
