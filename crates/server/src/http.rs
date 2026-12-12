//! The HTTP side: three routes, the token, and the one origin the page may call from.
//!
//!   GET  /health      "ok" (no token: it says nothing but that the process answers)
//!   GET  /v1/info     (token) what runs: backend, networks built, limits
//!   POST /v1/infer    (token) body = ONE camera picture of any size (JPEG, PNG or WebP, found by its first bytes; the server resizes it for every network asked for), query `depth=outdoor-small-266` and/or `seg=192x384`; answer = `birdseye_core::wire`
//!   POST /v1/frame    (token) body = `birdseye_core::fsdp` picture(s) at the networks' input size (what the page sends), same query, same answer
use crate::auth;
use crate::models::{Depth, Seg};
use crate::service::{Fault, Service};
use axum::body::Bytes;
use axum::extract::{Query, Request, State};
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use std::collections::HashMap;
use std::sync::Arc;

pub struct App {
    pub service: Service,
    pub token: String,
    /// the origins (scheme, host, port) whose pages may call this server
    pub origins: Vec<String>,
    pub max_body: usize,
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
            HeaderValue::from_static("GET, POST, OPTIONS"),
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

fn json_str(s: &str) -> String {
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
        "{{\"server\":{},\"backend\":{},\"describe\":{},\"loaded\":[{}],\"max_body\":{}}}",
        json_str(concat!("fsd-server ", env!("CARGO_PKG_VERSION"))),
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
