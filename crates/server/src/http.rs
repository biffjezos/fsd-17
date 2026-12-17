//! The HTTP side: three routes, the token, and the one origin the page may call from.
//!
//!   GET  /health      "ok" (no token: it says nothing but that the process answers)
//!   GET  /v1/info     (token) what runs: backend, networks built, limits
//!   POST /v1/infer    (token) body = ONE camera picture of any size (JPEG, PNG or WebP, found by its first bytes; the server resizes it for every network asked for), query `depth=outdoor-small-266` and/or `seg=192x384`; answer = `birdseye_core::wire`
//!   POST /v1/frame    (token) body = `birdseye_core::fsdp` picture(s) at the networks' input size (what the page sends), same query, same answer
//!   GET  /v1/models          (token) JSON: the networks this server can have and their state (ready, missing, downloading, failed), and the custom ones
//!   POST /v1/models/fetch    (token) `?id=outdoor-large` starts the server's own download from the original source (sha256 checked); poll /v1/models
//!   PUT  /v1/models/custom/<id> (token) `?sha256=<hex>` body = an ONNX depth network (NCHW 1x3xSxS, ImageNet normalised, metric depth out); used as `depth=custom-<id>-<S>`
//!   cleaning-network training (only with FSD_TRAIN_DIR; otherwise 404 that says so):
//!   GET  /v1/train/status    (token) JSON: running, steps, pairs, held-out score, loss, ms per step ...
//!   POST /v1/train/pairs     (token) body = one or more `birdseye_core::cleanwire` pairs
//!   POST /v1/train/control   (token) `?run=1` starts, `?run=0` stops (the weights are saved on stop); answers the status
//!   GET  /v1/train/weights   (token) the network file; `?have=<steps>` answers 204 when the server has nothing newer
//!   PUT  /v1/train/weights   (token) body = a network file, replaces the server's network (refused while training runs)
use crate::auth;
use crate::models::{Depth, Seg};
use crate::service::{Fault, Service};
use crate::trainer::Trainer;
use axum::body::Bytes;
use axum::extract::{Query, Request, State};
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::Router;
use std::collections::HashMap;
use std::sync::Arc;

pub struct App {
    pub service: Service,
    pub token: String,
    /// the origins (scheme, host, port) whose pages may call this server
    pub origins: Vec<String>,
    pub max_body: usize,
    /// the cleaning-network trainer (FSD_TRAIN_DIR); None = the training routes answer that training is off
    pub trainer: Option<Arc<Trainer>>,
}

type Shared = Arc<App>;

fn text(status: StatusCode, s: impl Into<String>) -> Response {
    (
        status,
        [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
        s.into(),
    )
        .into_response()
}

pub fn router(app: Shared) -> Router {
    Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/info", get(info))
        .route("/v1/infer", post(infer))
        .route("/v1/frame", post(frame))
        .route("/v1/models", get(models_list))
        .route("/v1/models/fetch", post(models_fetch))
        .route(
            "/v1/models/custom/{id}",
            put(models_custom).layer(axum::extract::DefaultBodyLimit::disable()),
        )
        .route("/v1/train/status", get(train_status))
        .route("/v1/train/pairs", post(train_pairs))
        .route("/v1/train/control", post(train_control))
        .route("/v1/train/weights", get(train_weights))
        .route("/v1/train/weights", put(train_put))
        .layer(middleware::from_fn_with_state(app.clone(), guard))
        .layer(axum::extract::DefaultBodyLimit::max(app.max_body))
        .with_state(app)
}

/// Cross-origin rules and the token, in front of every route. A preflight (OPTIONS) answers before the token is looked at, as browsers
/// send it without one; every other route except /health needs the token.
async fn guard(State(app): State<Shared>, req: Request, next: Next) -> Response {
    let origin = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let allowed = origin
        .as_ref()
        .filter(|o| app.origins.iter().any(|a| a == *o));
    let mut resp = if req.method() == Method::OPTIONS {
        match allowed {
            Some(_) => StatusCode::NO_CONTENT.into_response(),
            None => text(StatusCode::FORBIDDEN, "this origin may not call the server"),
        }
    } else if req.uri().path() == "/health" {
        next.run(req).await
    } else if let Some(o) = &origin {
        // a page of another origin gets nothing, not even an answer the browser would hide
        if allowed.is_none() {
            text(
                StatusCode::FORBIDDEN,
                format!("the origin {o} may not call this server (FSD_ORIGIN)"),
            )
        } else {
            authed(&app, req, next).await
        }
    } else {
        authed(&app, req, next).await
    };
    if let Some(o) = allowed {
        let h = resp.headers_mut();
        if let Ok(v) = HeaderValue::from_str(o) {
            h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, v);
        }
        h.insert(header::VARY, HeaderValue::from_static("Origin"));
        h.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static("authorization, content-type"),
        );
        h.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, PUT, OPTIONS"),
        );
        h.insert(
            header::ACCESS_CONTROL_EXPOSE_HEADERS,
            HeaderValue::from_static("server-timing"),
        );
        h.insert(
            header::ACCESS_CONTROL_MAX_AGE,
            HeaderValue::from_static("600"),
        );
    }
    resp
}

async fn authed(app: &App, req: Request, next: Next) -> Response {
    let ok = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(auth::bearer)
        .is_some_and(|t| auth::same(t.as_bytes(), app.token.as_bytes()));
    if ok {
        next.run(req).await
    } else {
        text(
            StatusCode::UNAUTHORIZED,
            "missing or wrong token (Authorization: Bearer <token>)",
        )
    }
}

pub fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

async fn info(State(app): State<Shared>) -> Response {
    let loaded = app
        .service
        .loaded()
        .await
        .iter()
        .map(|k| json_str(k))
        .collect::<Vec<_>>()
        .join(",");
    let body = format!(
        "{{\"server\":{},\"build\":{},\"clean_inputs\":[{},{},{}],\"clean_wire\":{},\"backend\":{},\"describe\":{},\"loaded\":[{}],\"max_body\":{}}}",
        json_str(concat!("fsd-server ", env!("CARGO_PKG_VERSION"))),
        json_str(&std::env::var("FSD_BUILD").unwrap_or_else(|_| "unknown".into())),
        birdseye_core::cleantrain::CH_IN_V1,
        birdseye_core::cleantrain::CH_IN,
        birdseye_core::cleantrain::CH_IN_DIFF,
        birdseye_core::cleanwire::VERSION,
        json_str(&app.service.backend.id()),
        json_str(&app.service.backend.describe()),
        loaded,
        app.max_body
    );
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        body,
    )
        .into_response()
}

async fn infer(state: State<Shared>, q: Query<HashMap<String, String>>, body: Bytes) -> Response {
    answer(state, q, body, false).await
}

async fn frame(state: State<Shared>, q: Query<HashMap<String, String>>, body: Bytes) -> Response {
    answer(state, q, body, true).await
}

async fn answer(
    State(app): State<Shared>,
    Query(q): Query<HashMap<String, String>>,
    body: Bytes,
    fsdp: bool,
) -> Response {
    let depth = match q.get("depth").map(|s| Depth::parse(s)).transpose() {
        Ok(d) => d,
        Err(e) => return text(StatusCode::BAD_REQUEST, e),
    };
    let seg = match q.get("seg").map(|s| Seg::parse(s)).transpose() {
        Ok(s) => s,
        Err(e) => return text(StatusCode::BAD_REQUEST, e),
    };
    let t = std::time::Instant::now();
    let result = if fsdp {
        app.service.infer_frame(body.to_vec(), depth, seg).await
    } else {
        app.service.infer(body.to_vec(), depth, seg).await
    };
    match result {
        Ok(bytes) => (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, "application/octet-stream".to_string()),
                (
                    header::HeaderName::from_static("server-timing"),
                    format!("total;dur={:.1}", t.elapsed().as_secs_f64() * 1000.0),
                ),
            ],
            bytes,
        )
            .into_response(),
        Err(f @ Fault::Request(_)) => text(StatusCode::BAD_REQUEST, f.text()),
        Err(f @ Fault::Server(_)) => text(StatusCode::INTERNAL_SERVER_ERROR, f.text()),
    }
}

fn train_off() -> Response {
    text(
        StatusCode::NOT_FOUND,
        "training is not enabled on this server (FSD_TRAIN_DIR is not set)",
    )
}

fn json(body: String) -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        body,
    )
        .into_response()
}

fn status_json(t: &Trainer) -> String {
    let s = t.status();
    format!(
        "{{\"enabled\":true,\"running\":{},\"steps\":{},\"pairs\":{},\"held_out\":{},\"trainable\":{},\"ring_mb\":{:.1},\"received\":{},\"loss\":{:.5},\"ms_step\":{:.1},\"report\":{},\"note\":{},\"saved\":{},\"dir\":{},\"device\":{}}}",
        s.stats.running,
        s.steps,
        s.pairs,
        s.held_out,
        s.trainable,
        s.ring_mb,
        s.stats.received,
        s.stats.loss,
        s.stats.ms_step,
        json_str(&s.stats.report),
        json_str(&s.stats.note),
        json_str(&s.stats.saved),
        json_str(&s.dir),
        json_str(&t.device_text())
    )
}

async fn train_status(State(app): State<Shared>) -> Response {
    let Some(t) = app.trainer.clone() else {
        return train_off();
    };
    match tokio::task::spawn_blocking(move || status_json(&t)).await {
        Ok(b) => json(b),
        Err(e) => text(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("the status failed: {e}"),
        ),
    }
}

async fn train_pairs(State(app): State<Shared>, body: Bytes) -> Response {
    let Some(t) = app.trainer.clone() else {
        return train_off();
    };
    let r =
        tokio::task::spawn_blocking(move || t.add_pairs(&body).map(|n| (n, status_json(&t)))).await;
    match r {
        Ok(Ok((_, b))) => json(b),
        Ok(Err(e)) => text(StatusCode::BAD_REQUEST, e),
        Err(e) => text(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("the pairs failed: {e}"),
        ),
    }
}

async fn train_control(
    State(app): State<Shared>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let Some(t) = app.trainer.clone() else {
        return train_off();
    };
    let on = match q.get("run").map(String::as_str) {
        Some("1") => true,
        Some("0") => false,
        _ => {
            return text(
                StatusCode::BAD_REQUEST,
                "say ?run=1 (start) or ?run=0 (stop)",
            )
        }
    };
    match tokio::task::spawn_blocking(move || {
        t.set_running(on);
        status_json(&t)
    })
    .await
    {
        Ok(b) => json(b),
        Err(e) => text(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("the control failed: {e}"),
        ),
    }
}

async fn train_weights(
    State(app): State<Shared>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let Some(t) = app.trainer.clone() else {
        return train_off();
    };
    let have = match q.get("have").map(|v| v.parse::<u64>()).transpose() {
        Ok(h) => h,
        Err(_) => return text(StatusCode::BAD_REQUEST, "?have must be a number of steps"),
    };
    match tokio::task::spawn_blocking(move || t.weights()).await {
        Ok((bytes, steps)) => {
            if have.is_some_and(|h| steps <= h) {
                StatusCode::NO_CONTENT.into_response()
            } else {
                (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, "application/octet-stream")],
                    bytes,
                )
                    .into_response()
            }
        }
        Err(e) => text(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("the weights failed: {e}"),
        ),
    }
}

async fn train_put(State(app): State<Shared>, body: Bytes) -> Response {
    let Some(t) = app.trainer.clone() else {
        return train_off();
    };
    match tokio::task::spawn_blocking(move || t.put_weights(&body).map(|_| status_json(&t))).await {
        Ok(Ok(b)) => json(b),
        Ok(Err(e)) => text(StatusCode::BAD_REQUEST, e),
        Err(e) => text(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("the model failed: {e}"),
        ),
    }
}

async fn models_list(State(app): State<Shared>) -> Response {
    json(app.service.catalogue.json())
}

async fn models_fetch(
    State(app): State<Shared>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let Some(id) = q.get("id") else {
        return text(
            StatusCode::BAD_REQUEST,
            "say ?id=<network>, for example ?id=outdoor-large",
        );
    };
    match app.service.catalogue.fetch(id) {
        Ok(()) => json(app.service.catalogue.json()),
        Err(e) => text(StatusCode::BAD_REQUEST, e),
    }
}

/// A custom network, streamed to disk (it may be a gigabyte) while its sha256 is computed; kept only when the sha256 is the one asked for.
async fn models_custom(
    State(app): State<Shared>,
    axum::extract::Path(id): axum::extract::Path<String>,
    Query(q): Query<HashMap<String, String>>,
    req: Request,
) -> Response {
    use futures_util::StreamExt;
    use tokio::io::AsyncWriteExt;
    if !crate::catalogue::custom_id_ok(&id) {
        return text(
            StatusCode::BAD_REQUEST,
            "the id is 1 to 40 characters: a-z, 0-9 and _",
        );
    }
    let Some(want) = q
        .get("sha256")
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
    else {
        return text(
            StatusCode::BAD_REQUEST,
            "say ?sha256=<64 hex digits> of the file",
        );
    };
    let cat = app.service.catalogue.clone();
    let target = cat.custom_path(&id);
    let part = target.with_extension("onnx.part");
    let mut file = match tokio::fs::File::create(&part).await {
        Ok(f) => f,
        Err(e) => {
            return text(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("{}: {e}", part.display()),
            )
        }
    };
    let mut h = birdseye_core::sha256::Sha256::new();
    let mut total = 0u64;
    let mut body = req.into_body().into_data_stream();
    let fail = |status: StatusCode, msg: String, part: std::path::PathBuf| async move {
        let _ = tokio::fs::remove_file(&part).await;
        text(status, msg)
    };
    while let Some(chunk) = body.next().await {
        let chunk = match chunk {
            Ok(c) => c,
            Err(e) => {
                return fail(
                    StatusCode::BAD_REQUEST,
                    format!("the upload broke off: {e}"),
                    part,
                )
                .await
            }
        };
        total += chunk.len() as u64;
        if total > crate::catalogue::MAX_CUSTOM {
            return fail(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!(
                    "more than {} MB: one ONNX file stops at 2 GB",
                    crate::catalogue::MAX_CUSTOM / 1_000_000
                ),
                part,
            )
            .await;
        }
        h.update(&chunk);
        if let Err(e) = file.write_all(&chunk).await {
            return fail(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("writing the file: {e}"),
                part,
            )
            .await;
        }
    }
    if let Err(e) = file.flush().await {
        return fail(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("writing the file: {e}"),
            part,
        )
        .await;
    }
    drop(file);
    let got = h.finish_hex();
    if total == 0 || got != want {
        return fail(
            StatusCode::BAD_REQUEST,
            format!(
                "the {total} bytes that arrived have sha256 {}, not the {} asked for; nothing was kept",
                &got[..12],
                &want[..12]
            ),
            part,
        )
        .await;
    }
    if let Err(e) = tokio::fs::rename(&part, &target).await {
        return fail(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("{}: {e}", target.display()),
            part,
        )
        .await;
    }
    // a network of this id that was built from an older file is built again from the new one
    app.service.forget(&format!("depth-custom-{id}-")).await;
    json(cat.json())
}
