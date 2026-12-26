//! One picture in, depth and classes out: decoding, the network input, the networks on the chosen backend, the answer.
use crate::backend::{Backend, Runner};
use crate::models::{self, Depth, Seg};
use hmmly_wire::picture as fsdp;
use hmmly_wire::reply::{self as wire, Reply};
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

    /// The answer for one camera picture (JPEG, PNG or WebP, found by its first bytes).
    pub async fn infer(
        &self,
        picture: Vec<u8>,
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
        tokio::task::spawn_blocking(move || run(&picture, depth, dr, seg, sr))
            .await
            .map_err(|e| Fault::Server(format!("the picture's run panicked: {e}")))?
    }
}

impl Service {
    /// The answer for a request body of `FSDP` pictures (one per network asked for, each exactly the network's input size).
    pub async fn infer_frame(
        &self,
        body: Vec<u8>,
        depth: Option<Depth>,
        seg: Option<Seg>,
    ) -> Result<Vec<u8>, Fault> {
        if depth.is_none() && seg.is_none() {
            return Err(Fault::Request(
                "ask for something: ?depth=outdoor-small-266 and/or ?seg=192x384".into(),
            ));
        }
        // the cheap checks first: a wrong picture is a 400 before any network is built
        let (d2, s2) = (depth.clone(), seg);
        let frame = tokio::task::spawn_blocking(move || decode_frame(&body, &d2, &s2))
            .await
            .map_err(|e| Fault::Server(format!("decoding the picture panicked: {e}")))??;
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
        tokio::task::spawn_blocking(move || run_frame(frame, depth, dr, sr))
            .await
            .map_err(|e| Fault::Server(format!("the picture's run panicked: {e}")))?
    }
}

/// One camera picture in any format the library reads, found by its first bytes (never by a name or a query): JPEG, PNG, WebP (lossy or lossless). Every refusal is a 400 with the library's text.
fn decode_picture(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), Fault> {
    let p = hmmly_image::decode::decode_picture(bytes)
        .map_err(|e| Fault::Request(format!("the body is no picture the server reads: {e}")))?;
    Ok((p.width, p.height, p.rgba))
}

fn ms(t: Instant) -> f32 {
    t.elapsed().as_secs_f32() * 1000.0
}

fn run_depth(d: &Depth, r: &dyn Runner, input: &[f32]) -> Result<(Vec<u16>, f32), Fault> {
    let t = Instant::now();
    let out = r.run(input).map_err(Fault::Server)?;
    if out.data.len() != d.size * d.size {
        return Err(Fault::Server(format!(
            "the depth network answered {:?} ({} values), {} were expected",
            out.shape,
            out.data.len(),
            d.size * d.size
        )));
    }
    Ok((out.data.iter().map(|&m| wire::quantise(m)).collect(), ms(t)))
}

/// width, height and the class of each pixel
type ClassMap = (usize, usize, Vec<u8>);

fn run_seg(r: &dyn Runner, input: &[f32]) -> Result<(ClassMap, f32), Fault> {
    let t = Instant::now();
    let out = r.run(input).map_err(Fault::Server)?;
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
    Ok(((ow, oh, label), ms(t)))
}

fn run(
    picture: &[u8],
    depth: Option<Depth>,
    dr: Option<Arc<dyn Runner>>,
    seg: Option<Seg>,
    sr: Option<Arc<dyn Runner>>,
) -> Result<Vec<u8>, Fault> {
    let t = Instant::now();
    let (w, h, rgba) = decode_picture(picture)?;
    let mut reply = Reply {
        ms_decode: ms(t),
        ..Reply::default()
    };
    if let (Some(d), Some(r)) = (depth, dr) {
        let input = hmmly_image::resize::imagenet_planar(w, h, &rgba, d.size, d.size)
            .map_err(|e| Fault::Server(e.to_string()))?;
        let (map, t) = run_depth(&d, r.as_ref(), &input)?;
        reply.depth = Some((d.size, map));
        reply.ms_depth = t;
    }
    if let (Some(s), Some(r)) = (seg, sr) {
        let input = hmmly_image::resize::imagenet_planar(w, h, &rgba, s.w, s.h)
            .map_err(|e| Fault::Server(e.to_string()))?;
        let (map, t) = run_seg(r.as_ref(), &input)?;
        reply.seg = Some(map);
        reply.ms_seg = t;
    }
    wire::encode(&reply).map_err(|e| Fault::Server(e.to_string()))
}

/// One picture for each of the two networks.
const MAX_PICTURES: usize = 2;

/// What the request's pictures are, checked against what it asks for: one picture per network, of exactly the network's input size.
struct Frame {
    depth: Option<Vec<f32>>,
    seg: Option<Vec<f32>>,
    ms_decode: f32,
}

fn decode_frame(body: &[u8], depth: &Option<Depth>, seg: &Option<Seg>) -> Result<Frame, Fault> {
    let t = Instant::now();
    let pictures =
        fsdp::decode_all(body, MAX_PICTURES).map_err(|e| Fault::Request(e.to_string()))?;
    let (mut dp, mut sp) = (None, None);
    for p in pictures {
        let slot = match p.kind {
            fsdp::Kind::Depth => &mut dp,
            fsdp::Kind::Seg => &mut sp,
        };
        if slot.replace(p).is_some() {
            return Err(Fault::Request(
                "the body holds two pictures of the same kind".into(),
            ));
        }
    }
    let take = |p: Option<fsdp::Picture>,
                kind: fsdp::Kind,
                want: Option<(usize, usize)>|
     -> Result<Option<Vec<f32>>, Fault> {
        match (p, want) {
            (None, None) => Ok(None),
            (Some(_), None) => Err(Fault::Request(format!(
                "the body holds a {} picture but the request asks for no {} network",
                kind.name(),
                kind.name()
            ))),
            (None, Some(_)) => Err(Fault::Request(format!(
                "the request asks for the {} network but the body holds no {} picture",
                kind.name(),
                kind.name()
            ))),
            (Some(p), Some((w, h))) => {
                if (p.w, p.h) != (w, h) {
                    return Err(Fault::Request(format!(
                        "the {} network takes {w} x {h} pixels (width x height), the picture is {} x {}",
                        kind.name(),
                        p.w,
                        p.h
                    )));
                }
                Ok(Some(
                    hmmly_image::resize::imagenet_from_rgb8(p.w, p.h, &p.rgb)
                        .map_err(|e| Fault::Request(e.to_string()))?,
                ))
            }
        }
    };
    let depth_in = take(
        dp,
        fsdp::Kind::Depth,
        depth.as_ref().map(|d| (d.size, d.size)),
    )?;
    let seg_in = take(sp, fsdp::Kind::Seg, seg.as_ref().map(|s| (s.w, s.h)))?;
    Ok(Frame {
        depth: depth_in,
        seg: seg_in,
        ms_decode: ms(t),
    })
}

fn run_frame(
    frame: Frame,
    depth: Option<Depth>,
    dr: Option<Arc<dyn Runner>>,
    sr: Option<Arc<dyn Runner>>,
) -> Result<Vec<u8>, Fault> {
    let mut reply = Reply {
        ms_decode: frame.ms_decode,
        ..Reply::default()
    };
    if let (Some(d), Some(r), Some(input)) = (depth, dr, frame.depth) {
        let (map, t) = run_depth(&d, r.as_ref(), &input)?;
        reply.depth = Some((d.size, map));
        reply.ms_depth = t;
    }
    if let (Some(r), Some(input)) = (sr, frame.seg) {
        let (map, t) = run_seg(r.as_ref(), &input)?;
        reply.seg = Some(map);
        reply.ms_seg = t;
    }
    wire::encode(&reply).map_err(|e| Fault::Server(e.to_string()))
}

#[cfg(test)]
mod picture_tests {
    use super::*;

    /// A PNG signature and header that claims `w` x `h` pixels, with a correct CRC and nothing after it.
    fn png_header(w: u32, h: u32) -> Vec<u8> {
        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let mut ihdr = b"IHDR".to_vec();
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(&ihdr);
        let mut crc = 0xFFFF_FFFFu32;
        for b in &ihdr {
            crc ^= u32::from(*b);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        png.extend_from_slice(&(!crc).to_be_bytes());
        png
    }

    /// A picture the library refuses (an unknown format, an empty body, a cut-off file) is a request fault (HTTP 400) whose text says why. The decoding and the size limit are tested in the library.
    #[test]
    fn every_refusal_of_the_library_is_a_request_fault_with_its_reason() {
        let cases: [(Vec<u8>, &str); 3] = [
            (b"GIF89a....".to_vec(), "47 49 46 38"),
            (Vec::new(), "nothing"),
            (png_header(61, 37), "not a valid PNG"),
        ];
        for (body, want) in cases {
            let e = decode_picture(&body).unwrap_err();
            assert!(matches!(e, Fault::Request(_)), "{}", e.text());
            assert!(e.text().contains(want), "{want}: {}", e.text());
        }
    }
}
