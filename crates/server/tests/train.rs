//! Training the cleaning network on the server. Limits written BEFORE the first run:
//!  1. Without FSD_TRAIN_DIR every training route answers 404 whose text says FSD_TRAIN_DIR; with it, every route answers 401 without
//!     the token (and with a wrong one);
//!  2. pairs: a good body of two pairs is 200 and the status counts them; a body cut in the middle and a body that is not pairs are 400
//!     with a reason, and nothing of a bad body is kept (the count does not move);
//!  3. control: `?run=2` is 400; `?run=1` with too few pairs does not train and the note says how many are needed;
//!  4. learning: after 110 synthetic pairs (a learnable correction) and training runs, the steps rise above 30, the loss is a finite
//!     number, and the weights route returns a file that `Net::from_bytes` loads, with the same step count as the status says;
//!  5. `?have=<steps>`: 204 when the server has nothing newer, 200 with a file when it has;
//!  6. PUT is refused (400) while training runs; after stopping, a saved file from another network is accepted and its steps show in the
//!     status, a file that is not a network is 400;
//!     (6b) a wider network (`layers_unet_wide`, 936,996 weights) replaces it as it is and GET returns the same bytes; the later restart reads its 12 steps;
//!  7. stopping writes the weights to FSD_TRAIN_DIR; a second trainer opened on the same folder starts at the same step count.
mod common;
use birdseye_core::cleantrain::Net;
use birdseye_core::cleanwire;
use common::*;
use fsd_server::trainer::Trainer;
use std::time::{Duration, Instant};

fn auth() -> Vec<(&'static str, String)> {
    vec![("Authorization", format!("Bearer {TOKEN}"))]
}

async fn call(addr: &str, method: &str, path: &str, body: &[u8]) -> Reply {
    let a = auth();
    let h: Vec<(&str, &str)> = a.iter().map(|(k, v)| (*k, v.as_str())).collect();
    request(addr, method, path, &h, body).await
}

/// A learnable world: the truth is the render with a colour shift, holes filled with a constant (same as the core's unit test).
fn pair(k: usize) -> Vec<u8> {
    let (w, h) = (64usize, 64usize);
    let mut render = vec![0u8; w * h * 4];
    let mut truth = vec![0u8; w * h * 4];
    let depth = vec![100u8; w * h];
    for i in 0..w * h {
        let (x, y) = (i % w, i / w);
        let hole = (x / 8 + y / 8 + k).is_multiple_of(5);
        let v = ((x * 3 + y * 2) % 200) as u8;
        if !hole {
            render[i * 4..i * 4 + 4].copy_from_slice(&[v, v / 2, 40, 255]);
        }
        truth[i * 4..i * 4 + 4].copy_from_slice(&[v.saturating_add(30), v / 2, 70, 130]);
    }
    cleanwire::encode(false, (w, h), &render, &depth, &truth).unwrap()
}

fn num(json: &str, key: &str) -> f64 {
    let k = format!("\"{key}\":");
    let at = json.find(&k).unwrap_or_else(|| panic!("{key} in {json}")) + k.len();
    json[at..]
        .split([',', '}'])
        .next()
        .unwrap()
        .trim()
        .parse()
        .unwrap_or_else(|_| panic!("{key} is not a number in {json}"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn training_routes() {
    let models = std::env::temp_dir().join("fsd-server-test-empty");
    std::fs::create_dir_all(&models).unwrap();
    // 1: off
    let off = serve("own", models.to_str().unwrap()).await;
    for (m, p) in [
        ("GET", "/v1/train/status"),
        ("POST", "/v1/train/pairs"),
        ("POST", "/v1/train/control?run=1"),
        ("GET", "/v1/train/weights"),
        ("PUT", "/v1/train/weights"),
    ] {
        let r = call(&off, m, p, b"x").await;
        assert_eq!(r.status, 404, "{m} {p}");
        assert!(r.text().contains("FSD_TRAIN_DIR"), "{}", r.text());
    }

    let dir = std::env::temp_dir().join(format!("fsd-train-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let t = Trainer::open(dir.clone(), 64, fsd_server::trainer::Device::Cpu).unwrap();
    let addr = serve_with("own", models.to_str().unwrap(), Some(t.clone())).await;
    for (m, p) in [
        ("GET", "/v1/train/status"),
        ("POST", "/v1/train/pairs"),
        ("POST", "/v1/train/control?run=1"),
        ("GET", "/v1/train/weights"),
        ("PUT", "/v1/train/weights"),
    ] {
        for hdr in [vec![], vec![("Authorization", "Bearer nope")]] {
            let r = request(&addr, m, p, &hdr, b"x").await;
            assert_eq!(r.status, 401, "{m} {p}");
        }
    }

    // 2
    let mut two = pair(0);
    two.extend(pair(1));
    let r = call(&addr, "POST", "/v1/train/pairs", &two).await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(num(&r.text(), "pairs"), 2.0);
    let cut = &two[..two.len() - 30];
    let r = call(&addr, "POST", "/v1/train/pairs", cut).await;
    assert_eq!(r.status, 400);
    assert!(!r.text().is_empty());
    let r = call(&addr, "POST", "/v1/train/pairs", b"this is not a pair").await;
    assert_eq!(r.status, 400);
    let r = call(&addr, "GET", "/v1/train/status", b"").await;
    assert_eq!(num(&r.text(), "pairs"), 2.0, "a bad body kept something");

    // 3
    let r = call(&addr, "POST", "/v1/train/control?run=2", b"").await;
    assert_eq!(r.status, 400);
    let r = call(&addr, "POST", "/v1/train/control?run=1", b"").await;
    assert_eq!(r.status, 200);
    std::thread::sleep(Duration::from_millis(1500));
    let r = call(&addr, "GET", "/v1/train/status", b"").await;
    assert_eq!(num(&r.text(), "steps"), 0.0, "{}", r.text());
    assert!(
        r.text().contains("16"),
        "the note names the 16 pairs needed: {}",
        r.text()
    );
    let r = call(&addr, "POST", "/v1/train/control?run=0", b"").await;
    assert_eq!(r.status, 200);

    // 4
    let mut many = Vec::new();
    for k in 2..110 {
        many.extend(pair(k));
    }
    let r = call(&addr, "POST", "/v1/train/pairs", &many).await;
    assert_eq!(r.status, 200, "{}", r.text());
    let r = call(&addr, "POST", "/v1/train/control?run=1", b"").await;
    assert_eq!(r.status, 200);
    let t0 = Instant::now();
    let steps = loop {
        let r = call(&addr, "GET", "/v1/train/status", b"").await;
        let s = num(&r.text(), "steps");
        if s > 30.0 {
            break s;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(240),
            "no training: {}",
            r.text()
        );
        tokio::time::sleep(Duration::from_millis(500)).await;
    };
    let r = call(&addr, "GET", "/v1/train/status", b"").await;
    let st = r.text();
    assert!(
        num(&st, "loss").is_finite() && num(&st, "loss") > 0.0,
        "{st}"
    );
    // 6 (while running)
    let w = call(&addr, "GET", "/v1/train/weights", b"").await;
    assert_eq!(w.status, 200);
    let r = call(&addr, "PUT", "/v1/train/weights", &w.body).await;
    assert_eq!(r.status, 400, "PUT while training must be refused");
    assert!(
        r.text().contains("running") || r.text().contains("stop"),
        "{}",
        r.text()
    );
    let r = call(&addr, "POST", "/v1/train/control?run=0", b"").await;
    assert_eq!(r.status, 200);
    let stopped = num(&r.text(), "steps");
    assert!(stopped >= steps);

    // 4 / 5
    let w = call(&addr, "GET", "/v1/train/weights", b"").await;
    assert_eq!(w.status, 200);
    let net = Net::from_bytes(&w.body).expect("the weights route returns a loadable network");
    assert_eq!(net.steps as f64, stopped);
    let r = call(
        &addr,
        "GET",
        &format!("/v1/train/weights?have={}", net.steps),
        b"",
    )
    .await;
    assert_eq!(r.status, 204);
    let r = call(
        &addr,
        "GET",
        &format!("/v1/train/weights?have={}", net.steps - 1),
        b"",
    )
    .await;
    assert_eq!(r.status, 200);
    let r = call(&addr, "GET", "/v1/train/weights?have=abc", b"").await;
    assert_eq!(r.status, 400);

    // 6 (stopped)
    let r = call(&addr, "PUT", "/v1/train/weights", b"not a network").await;
    assert_eq!(r.status, 400);
    let mut other = Net::fresh();
    other.steps = 777;
    let r = call(&addr, "PUT", "/v1/train/weights", &other.to_bytes()).await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(num(&r.text(), "steps"), 777.0);

    // 6b: a wider network (the one made for the bigger depth networks) replaces it as it is, and comes back byte for byte
    let mut wide = Net::from_layers(birdseye_core::cleantrain::layers_unet_wide(
        birdseye_core::cleantrain::CH_IN_DIFF,
    ));
    wide.steps = 12;
    let r = call(&addr, "PUT", "/v1/train/weights", &wide.to_bytes()).await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(num(&r.text(), "steps"), 12.0);
    let r = call(&addr, "GET", "/v1/train/weights", b"").await;
    assert_eq!(
        r.body,
        wide.to_bytes(),
        "the wide network comes back unchanged"
    );
    assert_eq!(wide.params.len(), 936_996);

    // 7
    t.shutdown();
    let again = Trainer::open(dir.clone(), 64, fsd_server::trainer::Device::Cpu).unwrap();
    assert_eq!(again.status().steps, 12, "the saved network is read back");
    again.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
}
