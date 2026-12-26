//! The picture route with the real networks. Needs the network files: FSD_TEST_MODELS = a folder with depth_outdoor_small_<size>.onnx for the
//! sizes below, the Small outdoor checkpoint and segformer_cityscapes_b0.onnx; FSD_TEST_JPEGS = pictures (comma separated; a mix of portrait
//! and landscape); run with `--ignored`. FSD_TEST_DEPTH (default 518) and FSD_TEST_SEG (default 384x768, turned for a portrait picture).
//!
//! What is measured: the page's local path is "area-average the camera picture to the network size, run the network on the f32 numbers".
//! The remote path is "area-average, round to 8 bits, convert to YCbCr 4:2:0, predict, deflate (FSDP), server, wire answer". The REFERENCE
//! is the first path (the engine run directly in this process). Limits written BEFORE the first run (a chroma-subsampled 8-bit picture
//! cannot be exact; these are in the range the JPEG tests of the same pictures gave, q90 of the full picture: depth 0.11 % median / 1.3 % p95,
//! classes 99.6 %; q95 of a network-size picture: 0.45 % / 4.5 %):
//!  1. depth: the median over all pixels of |server - reference| / reference is at most 0.5 % and the 95th percentile at most 4 % (per
//!     picture, the WORST picture counts), apart from the quantisation step of the answer (1/256 m);
//!  2. segmentation: the class maps agree on at least 98.5 % of the pixels (the worst picture counts);
//!  3. the compressed answer is at most 70 % of the uncompressed one (prediction: 40-60 %; the answer is lossless, tested in birdseye-core);
//!  4. a request of the wrong size for the network is refused (in http_rules.rs) and the right one answers 200 (here).
//!
//! FIRST RUN (seven pictures: one frame of a street video and six DIODE laser-dataset frames, 1024x768 full-chroma PNGs): limits 1 and 2 were
//! MISSED on the six DIODE frames (median up to 6.6 %, classes down to 90.6 %), met on the video frame (0.39 % / 3.0 % / 99.7 %). The diagnosis
//! printed below showed the 8-bit rounding costs 0.03-0.07 % and the whole difference is the chroma 4:2:0 (those frames have colour detail and
//! colour noise: mean pixel error 4.9 of 255 against 0.18 for the video frame). Prediction for round 2, written BEFORE it ran: a camera
//! delivers 4:2:0 already, so frames of H.264 clips (4:2:0 sources) pass the SAME limits (decoded to full chroma by ffmpeg, as a browser would).
//! ROUND 2 (nine H.264 frames: six of a street video, three of a portrait clip) ALSO MISSED limits 1 and 2 (prediction wrong): depth median up to 1.66 %,
//! p95 up to 6.4 %, classes down to 96.9 %. 8-bit rounding alone cost 0.1-0.25 %, the 4:2:0 chroma the rest (mean pixel error 0.4-0.8 of 255 was
//! enough). So `Mode::Sub420` does not meet the limits on any picture set but the one video frame; a lossless mode was added (G, R-G, B-G).
//! ROUND 3, written BEFORE it ran: `Mode::Lossless` (FSD_TEST_MODE=lossless, the default here) on the same sixteen pictures meets the SAME limits
//! 1-3 (prediction: median at most 0.3 % because only the 8-bit rounding remains; the size is 1.3-1.8 x that of 4:2:0, not limited, printed).
//! ROUND 3 RESULT (sixteen pictures, 518 px depth and 384x768 segmentation): depth median at most 0.457 % (limit 1 met), p95 at most 2.61 % (met),
//! the compressed answer 36-51 % of the raw one (limit 3 met), classes agree on at least 98.84 % on fifteen pictures and 98.40 % on one (limit 2,
//! 98.5 %, MISSED by 0.1 point on that one picture; the floor is the 8-bit rounding of the picture, which cannot go below without sending floats).
//! The sizes of the lossless pictures are in CLAUDE.md.
//! Not limited, printed: bytes of every picture, encode and decode milliseconds, server milliseconds, answer bytes.
mod common;
use birdseye_core::{fsdp, wire};
use common::*;
use fsd_nn::{onnx::Model, plan::Plan};
use hmmly_image::resize;
use std::time::Instant;

fn env(name: &str, default: Option<&str>) -> String {
    std::env::var(name)
        .ok()
        .or(default.map(str::to_string))
        .unwrap_or_else(|| panic!("{name} is not set"))
}

/// The page's picture for a network: area-averaged planar 0..1 -> interleaved bytes (what it would send).
fn network_picture(w: usize, h: usize, rgba: &[u8], ow: usize, oh: usize) -> Vec<u8> {
    let planar = resize::rgba_to_planar_area(w, h, rgba, ow, oh).unwrap();
    let n = ow * oh;
    let mut out = vec![0u8; 3 * n];
    for i in 0..n {
        for c in 0..3 {
            out[i * 3 + c] = (planar[c * n + i] * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn percentile(v: &mut [f32], p: f32) -> f32 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f32 * p) as usize]
}

#[tokio::test]
#[ignore = "needs the network files (FSD_TEST_MODELS, FSD_TEST_JPEGS)"]
async fn frame_against_the_engine_run_directly() {
    let models = env("FSD_TEST_MODELS", None);
    let jpegs = env("FSD_TEST_JPEGS", None);
    let depth_size: usize = env("FSD_TEST_DEPTH", Some("518")).parse().unwrap();
    let seg_hw: (usize, usize) = {
        let s = env("FSD_TEST_SEG", Some("384x768"));
        let (a, b) = s.split_once('x').unwrap();
        (a.parse().unwrap(), b.parse().unwrap())
    };
    let mode = match env("FSD_TEST_MODE", Some("lossless")).as_str() {
        "sub420" => fsdp::Mode::Sub420,
        "lossless" => fsdp::Mode::Lossless,
        m => panic!("FSD_TEST_MODE is lossless or sub420, not {m}"),
    };
    println!("mode {mode:?}");
    let dir = std::path::Path::new(&models);
    let addr = serve("own", &models).await;
    let auth = format!("Bearer {TOKEN}");

    let dm = Model::from_parts(
        &std::fs::read(dir.join(format!("depth_outdoor_small_{depth_size}.onnx"))).unwrap(),
        Some(
            &std::fs::read(dir.join("depth_anything_v2_metric_outdoor_small.safetensors")).unwrap(),
        ),
    )
    .unwrap();
    let depth_plan = Plan::new(&dm, &[1, 3, depth_size, depth_size]).unwrap();
    let sm = Model::from_parts(
        &std::fs::read(dir.join("segformer_cityscapes_b0.onnx")).unwrap(),
        None,
    )
    .unwrap();

    let (mut worst_med, mut worst_p95, mut worst_agree, mut worst_step, mut worst_ratio) =
        (0f32, 0f32, 1f64, 0f32, 0f32);
    for path in jpegs.split(',') {
        let jpeg = std::fs::read(path).unwrap();
        let mut dec =
            zune_jpeg::JpegDecoder::new(zune_jpeg::zune_core::bytestream::ZCursor::new(&jpeg));
        let rgb = dec.decode().unwrap();
        let (w, h) = dec.dimensions().unwrap();
        let rgba: Vec<u8> = rgb
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect();
        let portrait = h > w;
        let (sh, sw) = if portrait {
            (seg_hw.1, seg_hw.0)
        } else {
            seg_hw
        };

        // the pictures the page would send
        let dpic = network_picture(w, h, &rgba, depth_size, depth_size);
        let spic = network_picture(w, h, &rgba, sw, sh);
        let t = Instant::now();
        let d_bytes = fsdp::encode(fsdp::Kind::Depth, mode, depth_size, depth_size, &dpic).unwrap();
        let s_bytes = fsdp::encode(fsdp::Kind::Seg, mode, sw, sh, &spic).unwrap();
        let enc_ms = t.elapsed().as_secs_f64() * 1000.0;
        let body = [d_bytes.clone(), s_bytes.clone()].concat();
        let query = format!("depth=outdoor-small-{depth_size}&seg={sh}x{sw}");
        let t = Instant::now();
        let r = request(
            &addr,
            "POST",
            &format!("/v1/frame?{query}"),
            &[("Authorization", &auth)],
            &body,
        )
        .await;
        let total = t.elapsed().as_secs_f64();
        assert_eq!(r.status, 200, "{}", r.text());
        let a = wire::decode(&r.body).unwrap();
        let (ds, depth) = a.depth.clone().unwrap();
        let (ow, oh, labels) = a.seg.clone().unwrap();
        assert_eq!((ds, ow, oh), (depth_size, sw / 4, sh / 4));

        // the reference: the engine on the f32 input of the same picture, no 8-bit rounding, no chroma loss
        let din = resize::imagenet_planar(w, h, &rgba, depth_size, depth_size).unwrap();
        let reference = depth_plan.run(&din).unwrap().into_floats().unwrap();
        let mut rel: Vec<f32> = reference
            .iter()
            .zip(&depth)
            .map(|(m, q)| (m - f32::from(*q) / wire::DEPTH_UNIT).abs() / m.max(0.05))
            .collect();
        let med = percentile(&mut rel, 0.5);
        let p95 = percentile(&mut rel, 0.95);
        let step = reference
            .iter()
            .zip(&depth)
            .map(|(m, q)| (m - f32::from(*q) / wire::DEPTH_UNIT).abs())
            .fold(0f32, f32::max);
        // diagnosis (no limit): where does the difference come from? the same engine on (a) the 8-bit rounded picture and (b) the picture that
        // went through FSDP (8-bit + chroma 4:2:0), against the f32 reference
        let med_of = |input: &[f32]| {
            let out = depth_plan.run(input).unwrap().into_floats().unwrap();
            let mut r: Vec<f32> = reference
                .iter()
                .zip(&out)
                .map(|(m, q)| (m - q).abs() / m.max(0.05))
                .collect();
            percentile(&mut r, 0.5)
        };
        let m_u8 = med_of(&resize::imagenet_from_rgb8(depth_size, depth_size, &dpic).unwrap());
        let (decoded, _) = fsdp::decode_one(&d_bytes).unwrap();
        let m_ycc =
            med_of(&resize::imagenet_from_rgb8(depth_size, depth_size, &decoded.rgb).unwrap());
        let chroma_err = dpic
            .iter()
            .zip(&decoded.rgb)
            .map(|(a, b)| (*a as i32 - *b as i32).abs() as f64)
            .sum::<f64>()
            / dpic.len() as f64;
        println!("   diagnosis: 8-bit rounding alone changes the median by {:.3} %, 8-bit + 4:2:0 by {:.3} %; mean pixel error of FSDP {chroma_err:.2} of 255", m_u8 * 100.0, m_ycc * 100.0);
        let sin = resize::imagenet_planar(w, h, &rgba, sw, sh).unwrap();
        let seg_plan = Plan::new(&sm, &[1, 3, sh, sw]).unwrap();
        let logits = seg_plan.run(&sin).unwrap().into_floats().unwrap();
        let n = (sh / 4) * (sw / 4);
        let agree = (0..n)
            .filter(|&i| {
                let best = (0..19)
                    .max_by(|&a, &b| logits[a * n + i].total_cmp(&logits[b * n + i]))
                    .unwrap();
                best as u8 == labels[i]
            })
            .count() as f64
            / n as f64;
        let raw_answer = 28 + depth.len() * 2 + labels.len();
        let ratio = r.body.len() as f32 / raw_answer as f32;
        println!(
            "{}: {w}x{h} -> depth {depth_size} ({} B, raw {} B) + seg {sh}x{sw} ({} B, raw {} B); encode {enc_ms:.0} ms; request {total:.2} s (server decode {:.0} ms, depth {:.0} ms, seg {:.0} ms); answer {} B of {raw_answer} ({:.0} %)\n   depth vs engine: median {:.3} %, p95 {:.2} %, largest step {step:.4} m; classes agree {:.2} %",
            std::path::Path::new(path).file_name().unwrap().to_string_lossy(),
            d_bytes.len(), dpic.len(), s_bytes.len(), spic.len(),
            a.ms_decode, a.ms_depth, a.ms_seg, r.body.len(), ratio * 100.0, med * 100.0, p95 * 100.0, agree * 100.0
        );
        worst_med = worst_med.max(med);
        worst_p95 = worst_p95.max(p95);
        worst_agree = worst_agree.min(agree);
        worst_step = worst_step.max(step);
        worst_ratio = worst_ratio.max(ratio);
    }
    println!(
        "WORST over pictures: depth median {:.3} %, p95 {:.2} %; classes agree {:.2} %; answer at most {:.0} % of raw",
        worst_med * 100.0,
        worst_p95 * 100.0,
        worst_agree * 100.0,
        worst_ratio * 100.0
    );
    assert!(worst_med <= 0.005, "limit 1: median {worst_med}");
    assert!(worst_p95 <= 0.04, "limit 1: p95 {worst_p95}");
    assert!(worst_agree >= 0.985, "limit 2: classes {worst_agree}");
    assert!(worst_ratio <= 0.70, "limit 3: answer {worst_ratio}");
}
