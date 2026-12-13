//! `fsd-server`: settings come from the environment and every one that matters has NO default:
//!   FSD_TOKEN     the one token (at least 32 characters: `openssl rand -hex 32`)
//!   FSD_ORIGIN    the page's origin, `https://biffjezos.github.io` (several: comma separated); any other origin is refused
//!   FSD_BACKEND   `own`, or `ort:cuda` / `ort:tensorrt,cuda` / `ort:rocm` ... (needs ORT_DYLIB_PATH)
//!   FSD_MODELS    the folder with the network files
//! Optional: FSD_ADDR (default 0.0.0.0:8080), FSD_PRELOAD (networks to build at start, comma separated: `outdoor-small-266,192x384`),
//! FSD_CONCURRENCY (pictures at once, default 1), FSD_MAX_BODY (bytes, default 8 MB), FSD_TRAIN_DIR (turns on training of the cleaning
//! network on this machine: where its weights are kept; without it the training routes say training is off), FSD_TRAIN_RING_MB (memory for
//! the training pairs, default 512).
use fsd_server::http::{self, App};
use fsd_server::models::{Depth, Seg};
use fsd_server::{auth, backend, service::Service};
use std::sync::Arc;

fn need(name: &str, why: &str) -> Result<String, String> {
    std::env::var(name)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .ok_or_else(|| format!("{name} is not set: {why}"))
}

async fn start() -> Result<(), String> {
    let token = need(
        "FSD_TOKEN",
        "the server has no token, so it would be open to everyone",
    )?;
    if token.len() < auth::MIN_TOKEN {
        return Err(format!(
            "FSD_TOKEN has {} characters, at least {} are needed (openssl rand -hex 32)",
            token.len(),
            auth::MIN_TOKEN
        ));
    }
    let origins: Vec<String> = need(
        "FSD_ORIGIN",
        "the page's origin, for example https://biffjezos.github.io",
    )?
    .split(',')
    .map(|o| o.trim().trim_end_matches('/').to_string())
    .filter(|o| !o.is_empty())
    .collect();
    let setting = need(
        "FSD_BACKEND",
        &format!(
            "it names what runs the networks; this build knows: {}",
            backend::known()
        ),
    )?;
    let models = need("FSD_MODELS", "the folder with the network files")?;
    let addr = std::env::var("FSD_ADDR").unwrap_or_else(|_| "0.0.0.0:8080".into());
    let concurrency = std::env::var("FSD_CONCURRENCY")
        .ok()
        .map(|v| {
            v.parse::<usize>()
                .map_err(|_| format!("FSD_CONCURRENCY '{v}' is not a number"))
        })
        .transpose()?
        .unwrap_or(1);
    let max_body = std::env::var("FSD_MAX_BODY")
        .ok()
        .map(|v| {
            v.parse::<usize>()
                .map_err(|_| format!("FSD_MAX_BODY '{v}' is not a number"))
        })
        .transpose()?
        .unwrap_or(8 << 20);

    let trainer = match std::env::var("FSD_TRAIN_DIR")
        .ok()
        .filter(|v| !v.trim().is_empty())
    {
        Some(dir) => {
            let ring = std::env::var("FSD_TRAIN_RING_MB")
                .ok()
                .map(|v| {
                    v.parse::<usize>()
                        .map_err(|_| format!("FSD_TRAIN_RING_MB '{v}' is not a number"))
                })
                .transpose()?
                .unwrap_or(512);
            let device = fsd_server::trainer::Device::from_setting(
                std::env::var("FSD_TRAIN_DEVICE").ok().as_deref(),
            )?;
            let t = fsd_server::trainer::Trainer::open(dir.into(), ring, device)?;
            eprintln!(
                "cleaning-network training is on ({}): {}",
                t.device_text(),
                t.status().stats.saved
            );
            Some(t)
        }
        None => None,
    };
    let b = backend::open(&setting)?;
    eprintln!("backend {}: {}", b.id(), b.describe());
    let service = Service::new(b, models.into(), concurrency);
    // networks named in FSD_PRELOAD are built now: a card or a file that does not work stops the start
    for item in std::env::var("FSD_PRELOAD")
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let t = std::time::Instant::now();
        let r = if item.contains('x') && !item.contains('-') {
            service.preload_seg(Seg::parse(item)?).await
        } else {
            service.preload_depth(&Depth::parse(item)?).await
        };
        r.map_err(|f| format!("FSD_PRELOAD {item}: {}", f.text()))?;
        eprintln!("built {item} in {:.1} s", t.elapsed().as_secs_f32());
    }
    let app = Arc::new(App {
        service,
        token,
        origins,
        max_body,
        trainer,
    });
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .map_err(|e| format!("cannot listen on {addr}: {e}"))?;
    eprintln!("listening on {addr} (plain http: put https in front, see docs/SERVER.md)");
    axum::serve(listener, http::router(app))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .map_err(|e| e.to_string())
}

#[tokio::main]
async fn main() {
    if let Err(e) = start().await {
        eprintln!("fsd-server did not start: {e}");
        std::process::exit(1);
    }
}
