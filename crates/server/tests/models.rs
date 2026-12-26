//! The real networks over HTTP. Needs the network files: FSD_TEST_MODELS = a folder with depth_outdoor_small_196.onnx, the Small outdoor
//! checkpoint and segformer_cityscapes_b0.onnx, FSD_TEST_JPEG = a picture, FSD_TEST_ORT_LIB = an ONNX Runtime library; run with `--ignored`.
//! Limits written BEFORE the first run:
//!  1. a JPEG for `depth=outdoor-small-196&seg=192x384` answers 200 and decodes with `birdseye_core::wire`: depth side 196, class map
//!     48 x 96 (a quarter of 192 x 384), every class below 19 and at least three different classes in the street picture;
//!  2. a body that is not a JPEG is 400 with "JPEG" in the text (the files are there now);
//!  3. a portrait segmentation (384x192) answers 96 x 48;
//!  4. the second request for the same networks is at most half the time of the first (the first builds them): the numbers are printed.
//!     FIRST RUN: this FAILED for the app's own engine (first 0.53 s, second 0.50 s: it plans a network in about 30 ms, so there is nothing
//!     to save). I moved the limit to the ONNX Runtime backend, which builds a session from the whole file, and said so in CLAUDE.md;
//!  5. the OTHER engine, same picture, same input: ONNX Runtime on the CPU (`ort:cpu`) against the app's own engine: depth within 0.01 m
//!     everywhere (a quantisation step is 0.004 m; the engines agreed to 0.0003 m before), class maps equal on at least 99.5 % of the pixels;
//!  6. the server's depth equals the app's engine run directly on the same decoded picture (quantisation only: at most 0.002 m).
mod common;
use birdseye_core::wire;
use common::*;
use std::time::Instant;

fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set"))
}

async fn ask(addr: &str, query: &str, body: &[u8]) -> (Reply, f64) {
    let auth = format!("Bearer {TOKEN}");
    let t = Instant::now();
    let r = request(
        addr,
        "POST",
        &format!("/v1/infer?{query}"),
        &[("Authorization", &auth)],
        body,
    )
    .await;
    (r, t.elapsed().as_secs_f64())
}

#[tokio::test]
#[ignore = "needs the network files (FSD_TEST_MODELS, FSD_TEST_JPEG, FSD_TEST_ORT_LIB)"]
async fn real_networks() {
    let (models, jpeg) = (
        env("FSD_TEST_MODELS"),
        std::fs::read(env("FSD_TEST_JPEG")).unwrap(),
    );
    std::env::set_var("ORT_DYLIB_PATH", env("FSD_TEST_ORT_LIB"));
    let own = serve("own", &models).await;

    // 2
    let (r, _) = ask(&own, "depth=outdoor-small-196", b"this is not a picture").await;
    assert_eq!(r.status, 400, "{}", r.text());
    assert!(r.text().contains("JPEG"), "{}", r.text());

    // 1, 4
    let q = "depth=outdoor-small-196&seg=192x384";
    let (r1, t1) = ask(&own, q, &jpeg).await;
    assert_eq!(r1.status, 200, "{}", r1.text());
    let a = wire::decode(&r1.body).unwrap();
    let (ds, depth) = a.depth.clone().unwrap();
    let (sw, sh, labels) = a.seg.clone().unwrap();
    assert_eq!((ds, sw, sh), (196, 96, 48));
    assert!(labels.iter().all(|&c| c < 19));
    let mut seen = [false; 19];
    for &c in &labels {
        seen[usize::from(c)] = true;
    }
    assert!(seen.iter().filter(|&&s| s).count() >= 3, "{seen:?}");
    let (r2, t2) = ask(&own, q, &jpeg).await;
    assert_eq!(r2.status, 200);
    println!(
        "own: first request {t1:.2} s, second {t2:.2} s; server says decode {:.0} ms, depth {:.0} ms, seg {:.0} ms; {} bytes sent",
        a.ms_decode, a.ms_depth, a.ms_seg, r1.body.len()
    );
    assert!(
        t2 <= t1 * 1.2,
        "the second request ({t2:.2} s) is slower than the first ({t1:.2} s)"
    );

    // 3
    let (r, _) = ask(&own, "seg=384x192", &jpeg).await;
    assert_eq!(r.status, 200, "{}", r.text());
    let p = wire::decode(&r.body).unwrap();
    assert_eq!(p.seg.map(|s| (s.0, s.1)), Some((48, 96)));

    // 6: the engine directly, on the same decoded picture
    {
        use fsd_nn::{onnx::Model, plan::Plan};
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
        let input = hmmly_image::resize::imagenet_planar(w, h, &rgba, 196, 196).unwrap();
        let dir = std::path::Path::new(&models);
        let m = Model::from_parts(
            &std::fs::read(dir.join("depth_outdoor_small_196.onnx")).unwrap(),
            Some(
                &std::fs::read(dir.join("depth_anything_v2_metric_outdoor_small.safetensors"))
                    .unwrap(),
            ),
        )
        .unwrap();
        let direct = Plan::new(&m, &[1, 3, 196, 196])
            .unwrap()
            .run(&input)
            .unwrap()
            .into_floats()
            .unwrap();
        let worst = direct
            .iter()
            .zip(&depth)
            .map(|(m, q)| (m - f32::from(*q) / wire::DEPTH_UNIT).abs())
            .fold(0.0f32, f32::max);
        println!("server depth against the engine run directly: worst {worst:.4} m");
        assert!(worst <= 0.002, "worst {worst}");
    }

    // 5: the other engine
    let ort = serve("ort:cpu", &models).await;
    let (ro, to1) = ask(&ort, q, &jpeg).await;
    assert_eq!(ro.status, 200, "{}", ro.text());
    let (ro2, to2) = ask(&ort, q, &jpeg).await;
    assert_eq!(ro2.status, 200);
    assert!(
        to2 <= 0.5 * to1,
        "ort: the second request ({to2:.2} s) is not half of the first ({to1:.2} s)"
    );
    let o = wire::decode(&ro.body).unwrap();
    let (_, od) = o.depth.clone().unwrap();
    let worst = depth
        .iter()
        .zip(&od)
        .map(|(a, b)| (f32::from(*a) - f32::from(*b)).abs() / wire::DEPTH_UNIT)
        .fold(0.0f32, f32::max);
    let (_, _, ol) = o.seg.clone().unwrap();
    let same = labels.iter().zip(&ol).filter(|(a, b)| a == b).count() as f64 / labels.len() as f64;
    println!(
        "ort:cpu: first {to1:.2} s, second {to2:.2} s (depth {:.0} ms, seg {:.0} ms); against own: depth worst {worst:.4} m, classes equal {:.2} %",
        o.ms_depth, o.ms_seg, same * 100.0
    );
    assert!(worst <= 0.01, "depth differs by {worst} m");
    assert!(same >= 0.995, "classes equal on {:.2} %", same * 100.0);
}
