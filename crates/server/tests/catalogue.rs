//! The server's list of networks, its own downloads and the upload of a custom network. Limits written BEFORE the first run:
//!  1. `/v1/models` needs the token; in an empty folder every network is "missing", Large (outdoor and indoor) is in the list with its
//!     size 1,341,322,868 bytes, and no custom network is listed;
//!  2. a family whose weights file has the right size and that has a graph file is "ready" and lists that graph's size; a weights file of
//!     the wrong size or a family without a graph file is not "ready";
//!  3. `fetch` of an unknown id is 400; a fetch whose graph files are missing ends as "failed: ... graph files", is not retried by itself, and
//!     leaves no weights file;
//!  4. a fetch from a source whose bytes have the wrong sha256 ends as "failed: sha256 ..." and leaves NO weights file and no .part file;
//!     a fetch from a right source ends "ready" with the weights file byte for byte equal to the source, while /v1/models shows
//!     "downloading" or "ready" only (never "ready" before the file is complete);
//!  5. an upload of a custom network with the right sha256 is kept (also at 9 MB, above the 8 MB limit of the picture routes) and listed; with
//!     a wrong sha256, without one, with a bad id (`A`, `a-b`, `../x`) or with an empty body it is refused 400 and nothing, not even a .part
//!     file, is left; a second upload with the same id replaces the file.
mod common;
use common::*;
use fsd_server::catalogue::{Catalogue, File};
use fsd_server::http::{self, App};
use fsd_server::service::Service;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn auth() -> [(&'static str, String); 1] {
    [("Authorization", format!("Bearer {TOKEN}"))]
}

fn fresh(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fsd-cat-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

async fn start(dir: &Path, cat: Option<Arc<Catalogue>>) -> String {
    let b = fsd_server::backend::open("own").unwrap();
    let mut service = Service::new(b, dir.into(), 1);
    if let Some(c) = cat {
        service.set_catalogue(c);
    }
    let app = Arc::new(App {
        service,
        token: TOKEN.into(),
        origins: vec![ORIGIN.into()],
        max_body: 8 << 20,
        trainer: None,
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, http::router(app)).await.unwrap();
    });
    format!("127.0.0.1:{}", addr.port())
}

fn sparse(p: &Path, n: u64) {
    std::fs::File::create(p).unwrap().set_len(n).unwrap();
}

async fn get_json(addr: &str, path: &str) -> String {
    let a = auth();
    let h: Vec<(&str, &str)> = a.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let r = request(addr, "GET", path, &h, b"").await;
    assert_eq!(r.status, 200, "{}", r.text());
    r.text()
}

fn state_of(list: &str, id: &str) -> String {
    let at = list.find(&format!("\"id\":\"{id}\"")).expect(id);
    let rest = &list[at..];
    let s = rest.find("\"state\":\"").unwrap() + 9;
    rest[s..rest[s..].find('"').unwrap() + s].to_string()
}

fn sha_hex(b: &[u8]) -> String {
    let mut h = birdseye_core::sha256::Sha256::new();
    h.update(b);
    h.finish_hex()
}

#[tokio::test]
async fn the_list_and_its_states() {
    let dir = fresh("list");
    let addr = start(&dir, None).await;
    // 1
    let r = request(&addr, "GET", "/v1/models", &[], b"").await;
    assert_eq!(r.status, 401);
    let l = get_json(&addr, "/v1/models").await;
    for id in [
        "outdoor-small",
        "indoor-small",
        "outdoor-base",
        "indoor-base",
        "outdoor-large",
        "indoor-large",
        "segformer",
    ] {
        assert_eq!(state_of(&l, id), "missing", "{id}");
    }
    assert!(l.contains("\"bytes\":1341322868"), "{l}");
    assert!(l.contains("\"custom\":[]"), "{l}");
    // 2
    sparse(
        &dir.join("depth_anything_v2_metric_outdoor_small.safetensors"),
        99_173_660,
    );
    let l = get_json(&addr, "/v1/models").await;
    assert_eq!(
        state_of(&l, "outdoor-small"),
        "missing",
        "no graph file yet"
    );
    sparse(&dir.join("depth_outdoor_small_196.onnx"), 1000);
    sparse(&dir.join("depth_outdoor_small_518.onnx"), 1000);
    let l = get_json(&addr, "/v1/models").await;
    assert_eq!(state_of(&l, "outdoor-small"), "ready");
    assert!(l.contains("\"sizes\":[196,518]"), "{l}");
    sparse(
        &dir.join("depth_anything_v2_metric_outdoor_small.safetensors"),
        5,
    );
    assert_eq!(
        state_of(&get_json(&addr, "/v1/models").await, "outdoor-small"),
        "missing",
        "a weights file of the wrong size"
    );
}

#[tokio::test]
async fn the_server_fetches_a_network_and_checks_it() {
    let src = fresh("src");
    let graphs = fresh("graphs");
    let dir = fresh("fetch");
    let bytes: Vec<u8> = (0..300_000u32).map(|i| (i * 7 % 251) as u8).collect();
    std::fs::write(src.join("good.bin"), &bytes).unwrap();
    std::fs::write(src.join("bad.bin"), &bytes[1..]).unwrap();
    let list = |good: bool| {
        vec![
            File {
                file: "depth_anything_v2_metric_outdoor_base.safetensors".into(),
                sha: sha_hex(&bytes),
                url: format!(
                    "file://{}",
                    src.join(if good { "good.bin" } else { "bad.bin" })
                        .display()
                ),
                bytes: bytes.len() as u64,
            },
            File {
                file: "depth_anything_v2_metric_indoor_base.safetensors".into(),
                sha: sha_hex(&bytes),
                url: format!("file://{}", src.join("good.bin").display()),
                bytes: bytes.len() as u64,
            },
        ]
    };
    let a = auth();
    let h: Vec<(&str, &str)> = a.iter().map(|(k, v)| (*k, v.as_str())).collect();
    // 3: unknown id; no graph files in the image
    let cat = Catalogue::with(dir.clone(), graphs.clone(), list(true));
    let addr = start(&dir, Some(cat)).await;
    let r = request(&addr, "POST", "/v1/models/fetch?id=nope", &h, b"").await;
    assert_eq!(r.status, 400, "{}", r.text());
    let r = request(&addr, "POST", "/v1/models/fetch?id=outdoor-base", &h, b"").await;
    assert_eq!(r.status, 200, "{}", r.text());
    let mut s = String::new();
    for _ in 0..50 {
        s = state_of(&get_json(&addr, "/v1/models").await, "outdoor-base");
        if s != "downloading" {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    assert!(s.starts_with("failed:") && s.contains("graph files"), "{s}");
    assert!(!dir
        .join("depth_anything_v2_metric_outdoor_base.safetensors")
        .exists());
    // 4: a graph file exists; a source with the wrong bytes
    std::fs::write(graphs.join("depth_outdoor_base_518.onnx"), b"graph").unwrap();
    std::fs::write(graphs.join("depth_indoor_base_518.onnx"), b"graph").unwrap();
    let cat = Catalogue::with(dir.clone(), graphs.clone(), list(false));
    let addr = start(&dir, Some(cat)).await;
    request(&addr, "POST", "/v1/models/fetch?id=outdoor-base", &h, b"").await;
    for _ in 0..100 {
        s = state_of(&get_json(&addr, "/v1/models").await, "outdoor-base");
        if s != "downloading" {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    assert!(s.starts_with("failed: sha256"), "{s}");
    assert!(!dir
        .join("depth_anything_v2_metric_outdoor_base.safetensors")
        .exists());
    assert!(!dir
        .join("depth_anything_v2_metric_outdoor_base.safetensors.part")
        .exists());
    // a right source
    let cat = Catalogue::with(dir.clone(), graphs.clone(), list(true));
    let addr = start(&dir, Some(cat)).await;
    request(&addr, "POST", "/v1/models/fetch?id=indoor-base", &h, b"").await;
    for _ in 0..100 {
        s = state_of(&get_json(&addr, "/v1/models").await, "indoor-base");
        assert!(s == "downloading" || s == "ready", "{s}");
        if s == "ready" {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    assert_eq!(s, "ready");
    assert_eq!(
        std::fs::read(dir.join("depth_anything_v2_metric_indoor_base.safetensors")).unwrap(),
        bytes
    );
    assert!(dir.join("depth_indoor_base_518.onnx").exists());
}

#[tokio::test]
async fn a_custom_network_is_kept_only_with_its_checksum() {
    let dir = fresh("custom");
    let addr = start(&dir, None).await;
    let a = auth();
    let h: Vec<(&str, &str)> = a.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let big: Vec<u8> = (0..9_000_000u32).map(|i| (i % 253) as u8).collect();
    let sha = sha_hex(&big);
    // 5: right checksum, above the picture routes' 8 MB limit
    let r = request(
        &addr,
        "PUT",
        &format!("/v1/models/custom/my_net?sha256={sha}"),
        &h,
        &big,
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(
        r.text()
            .contains("\"custom\":[{\"id\":\"my_net\",\"bytes\":9000000}]"),
        "{}",
        r.text()
    );
    assert_eq!(std::fs::read(dir.join("custom_my_net.onnx")).unwrap(), big);
    // wrong checksum, none, bad ids, empty body
    let wrong = "0".repeat(64);
    for (path, body) in [
        (
            format!("/v1/models/custom/other?sha256={wrong}"),
            big.clone(),
        ),
        ("/v1/models/custom/other".to_string(), big.clone()),
        (format!("/v1/models/custom/A?sha256={sha}"), big.clone()),
        (format!("/v1/models/custom/a-b?sha256={sha}"), big.clone()),
        (format!("/v1/models/custom/other?sha256={sha}"), Vec::new()),
    ] {
        let r = request(&addr, "PUT", &path, &h, &body).await;
        assert_eq!(r.status, 400, "{path}: {}", r.text());
    }
    let r = request(
        &addr,
        "PUT",
        &format!("/v1/models/custom/..%2Fx?sha256={sha}"),
        &h,
        &big,
    )
    .await;
    assert!(r.status == 400 || r.status == 404, "{}", r.status);
    let mut left: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    left.sort();
    assert_eq!(left, vec!["custom_my_net.onnx"], "nothing else is left");
    // replaced by a second upload with the same id
    let small = b"second".to_vec();
    let r = request(
        &addr,
        "PUT",
        &format!("/v1/models/custom/my_net?sha256={}", sha_hex(&small)),
        &h,
        &small,
    )
    .await;
    assert_eq!(r.status, 200);
    assert_eq!(
        std::fs::read(dir.join("custom_my_net.onnx")).unwrap(),
        small
    );
}
