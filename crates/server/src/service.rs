//! One picture in, depth and classes out: decoding, the network input, the networks on the chosen backend, the answer.
use crate::backend::{Backend, Runner};
use crate::models::{self, Depth, Seg};
use birdseye_core::fsdp;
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
    /// the network files this server has and how more get here
    pub catalogue: Arc<crate::catalogue::Catalogue>,
    runners: Mutex<HashMap<String, Arc<dyn Runner>>>,
    /// how many pictures run at once (a card works best on one at a time)
    slots: Semaphore,
}

impl Service {
    pub fn new(backend: Box<dyn Backend>, dir: PathBuf, concurrency: usize) -> Self {
        Self {
            backend: Arc::from(backend),
            catalogue: crate::catalogue::Catalogue::new(dir.clone()),
            dir,
            runners: Mutex::new(HashMap::new()),
            slots: Semaphore::new(concurrency.max(1)),
        }
    }

    /// Replaces the catalogue (tests give it their own list of files).
    pub fn set_catalogue(&mut self, c: Arc<crate::catalogue::Catalogue>) {
        self.catalogue = c;
    }

    /// Drops the built networks whose key starts with `prefix` (a file they were built from has been replaced).
    pub async fn forget(&self, prefix: &str) {
        self.runners
            .lock()
            .await
            .retain(|k, _| !k.starts_with(prefix));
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
    /// The answer for a request body of `fsdp` pictures (one per network asked for, each exactly the network's input size).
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

/// A decompression bomb is refused before the pixels exist: no side above 8192 pixels, no more than 64 MP.
const MAX_SIDE: u32 = 8192;

/// One camera picture in any format the server reads, found by its first bytes (never by a name or a query): JPEG, PNG, WebP (lossy or lossless).
fn decode_picture(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), Fault> {
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return decode_jpeg(bytes);
    }
    let format = if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
        image::ImageFormat::Png
    } else if bytes.len() > 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        image::ImageFormat::WebP
    } else {
        let head: Vec<String> = bytes.iter().take(4).map(|b| format!("{b:02x}")).collect();
        return Err(Fault::Request(format!(
            "the body is not a picture the server reads: JPEG, PNG and WebP are accepted (the body starts with {}, {} bytes)",
            if head.is_empty() { "nothing".into() } else { head.join(" ") },
            bytes.len()
        )));
    };
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(64 * 1024 * 1024 * 4);
    let mut reader = image::ImageReader::with_format(std::io::Cursor::new(bytes), format);
    reader.limits(limits);
    let img = reader
        .decode()
        .map_err(|e| Fault::Request(format!("the body is not a valid {format:?} picture: {e}")))?;
    let rgba = img.to_rgba8();
    Ok((
        rgba.width() as usize,
        rgba.height() as usize,
        rgba.into_raw(),
    ))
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
        let input = birdseye_core::resize::imagenet_planar(w, h, &rgba, d.size, d.size);
        let (map, t) = run_depth(&d, r.as_ref(), &input)?;
        reply.depth = Some((d.size, map));
        reply.ms_depth = t;
    }
    if let (Some(s), Some(r)) = (seg, sr) {
        let input = birdseye_core::resize::imagenet_planar(w, h, &rgba, s.w, s.h);
        let (map, t) = run_seg(r.as_ref(), &input)?;
        reply.seg = Some(map);
        reply.ms_seg = t;
    }
    wire::encode(&reply).map_err(Fault::Server)
}

/// What the request's pictures are, checked against what it asks for: one picture per network, of exactly the network's input size.
struct Frame {
    depth: Option<Vec<f32>>,
    seg: Option<Vec<f32>>,
    ms_decode: f32,
}

fn decode_frame(body: &[u8], depth: &Option<Depth>, seg: &Option<Seg>) -> Result<Frame, Fault> {
    let t = Instant::now();
    let pictures = fsdp::decode_all(body).map_err(Fault::Request)?;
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
                Ok(Some(birdseye_core::resize::imagenet_from_rgb8(
                    p.w, p.h, &p.rgb,
                )))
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
    wire::encode(&reply).map_err(Fault::Server)
}

#[cfg(test)]
mod picture_tests {
    use super::*;

    fn gradient(w: u32, h: u32) -> image::RgbImage {
        image::RgbImage::from_fn(w, h, |x, y| {
            image::Rgb([
                (x * 7 % 256) as u8,
                (y * 5 % 256) as u8,
                ((x + y) * 3 % 256) as u8,
            ])
        })
    }

    fn rgb_of(rgba: &[u8]) -> Vec<u8> {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect()
    }

    #[test]
    fn png_and_lossless_webp_come_back_exactly() {
        let img = gradient(61, 37);
        for fmt in [image::ImageFormat::Png, image::ImageFormat::WebP] {
            let mut bytes = std::io::Cursor::new(Vec::new());
            img.write_to(&mut bytes, fmt).unwrap();
            let (w, h, rgba) = decode_picture(bytes.get_ref()).unwrap();
            assert_eq!((w, h), (61, 37), "{fmt:?}");
            assert_eq!(
                rgb_of(&rgba),
                img.as_raw().as_slice(),
                "{fmt:?} must be exact"
            );
            assert!(rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        }
    }

    #[test]
    fn jpeg_is_found_by_its_first_bytes() {
        // a 1 x 1 JPEG made elsewhere is not available here; a cut-off JPEG header must be reported as a JPEG fault, not as an unknown format
        let e = decode_picture(&[0xFF, 0xD8, 0xFF, 0xE0, 0, 4]).unwrap_err();
        assert!(e.text().contains("JPEG"), "{}", e.text());
    }

    #[test]
    fn what_is_no_picture_is_refused_with_its_first_bytes() {
        let e = decode_picture(b"GIF89a....").unwrap_err();
        let t = e.text().to_string();
        assert!(
            t.contains("JPEG, PNG and WebP") && t.contains("47 49 46 38"),
            "{t}"
        );
        let e = decode_picture(&[]).unwrap_err();
        assert!(e.text().contains("nothing"), "{}", e.text());
        // looks like WebP but is cut off, and looks like PNG but is cut off: a fault that names the format
        let e = decode_picture(b"RIFF\x10\0\0\0WEBPVP8 ").unwrap_err();
        assert!(e.text().contains("WebP"), "{}", e.text());
        let e = decode_picture(&[0x89, b'P', b'N', b'G', 13, 10, 26, 10, 0, 0]).unwrap_err();
        assert!(e.text().contains("Png"), "{}", e.text());
    }

    #[test]
    fn a_picture_that_claims_a_huge_size_is_refused_before_it_is_decoded() {
        // a real PNG header (signature + IHDR) that says 70000 x 70000, with a correct CRC
        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(b"IHDR");
        ihdr.extend_from_slice(&70000u32.to_be_bytes());
        ihdr.extend_from_slice(&70000u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(&ihdr);
        let mut crc = 0xFFFF_FFFFu32;
        for b in &ihdr {
            crc ^= *b as u32;
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        png.extend_from_slice(&(!crc).to_be_bytes());
        let e = decode_picture(&png).unwrap_err();
        assert!(matches!(e, Fault::Request(_)), "{}", e.text());
    }

    /// Lossy WebP and JPEG against the reference decoders (libwebp and libjpeg through PIL): FSD_TEST_PAIRS = `file.webp=ref.png,file.jpg=ref.png`.
    /// Written before the run: the largest pixel difference is at most 4 of 255 and the mean at most 0.5 (decoders round the colour conversion differently).
    #[test]
    #[ignore = "needs FSD_TEST_PAIRS"]
    fn lossy_decoders_match_the_reference_decoders() {
        let pairs = std::env::var("FSD_TEST_PAIRS").unwrap();
        for pair in pairs.split(',') {
            let (a, b) = pair.split_once('=').unwrap();
            let (w, h, rgba) = decode_picture(&std::fs::read(a).unwrap()).unwrap();
            let r = image::open(b).unwrap().to_rgb8();
            assert_eq!((r.width() as usize, r.height() as usize), (w, h), "{a}");
            let mine = rgb_of(&rgba);
            let (mut max, mut sum) = (0i32, 0u64);
            for (x, y) in mine.iter().zip(r.as_raw()) {
                let d = (*x as i32 - *y as i32).abs();
                max = max.max(d);
                sum += d as u64;
            }
            let mean = sum as f64 / mine.len() as f64;
            eprintln!("{a}: max {max}, mean {mean:.3}");
            assert!(max <= 4 && mean <= 0.5, "{a}: max {max}, mean {mean}");
        }
    }
}
