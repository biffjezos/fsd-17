//! The server's rules that need no network file. Limits written BEFORE the first run:
//!  1. /health answers "ok" without a token; /v1/info and /v1/infer answer 401 without a token and with a wrong one (also with a token of
//!     the right length that differs in its last character), and 200 with the right one;
//!  2. a preflight from the allowed origin answers 204 with that origin in Access-Control-Allow-Origin and the allowed headers; from any
//!     other origin 403 and NO allow-origin header; a real request from another origin is refused 403 even with the right token; a request
//!     without an Origin header (curl, a script) is judged by the token alone;
//!  3. no depth and no seg is 400; a depth or segmentation name that is not a name is 400 (a body that is not a JPEG is tested in
//!     tests/models.rs, which has the network files; here a missing file is reported first, which is checked as 4);
//!  4. a request for a network whose file is missing is 500 whose text names the file and `fetch-models.sh`, and the server still answers
//!     /health and /v1/info afterwards (a failure is an answer, not a crash);
//!  5. /v1/info names the backend (`own`) and no secret (the token is not in the text).
mod common;
use common::*;

fn auth() -> [(&'static str, String); 1] {
    [("Authorization", format!("Bearer {TOKEN}"))]
}

#[tokio::test]
async fn token_and_origin_rules() {
    let dir = std::env::temp_dir().join("fsd-server-test-empty");
    std::fs::create_dir_all(&dir).unwrap();
    let addr = serve("own", dir.to_str().unwrap()).await;

    // 1
    let r = request(&addr, "GET", "/health", &[], b"").await;
    assert_eq!((r.status, r.text().as_str()), (200, "ok"));
    for hdr in [
        vec![],
        vec![("Authorization", "Bearer nope".to_string())],
        vec![(
            "Authorization",
            format!("Bearer {}X", &TOKEN[..TOKEN.len() - 1]),
        )],
        vec![("Authorization", format!("Basic {TOKEN}"))],
    ] {
        let h: Vec<(&str, &str)> = hdr.iter().map(|(k, v)| (*k, v.as_str())).collect();
        for path in ["/v1/info", "/v1/infer?depth=outdoor-small-196"] {
            let method = if path.starts_with("/v1/infer") {
                "POST"
            } else {
                "GET"
            };
            let r = request(&addr, method, path, &h, b"x").await;
            assert_eq!(r.status, 401, "{method} {path} with {hdr:?}");
        }
    }
    let a = auth();
    let h: Vec<(&str, &str)> = a.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let r = request(&addr, "GET", "/v1/info", &h, b"").await;
    assert_eq!(r.status, 200);
    // 5
    assert!(r.text().contains("\"backend\":\"own\""), "{}", r.text());
    assert!(!r.text().contains(TOKEN));

    // 2
    let r = request(
        &addr,
        "OPTIONS",
        "/v1/infer",
        &[
            ("Origin", ORIGIN),
            ("Access-Control-Request-Method", "POST"),
        ],
        b"",
    )
    .await;
    assert_eq!(r.status, 204);
    assert_eq!(r.header("access-control-allow-origin"), Some(ORIGIN));
    assert!(r
        .header("access-control-allow-headers")
        .unwrap()
        .contains("authorization"));
    let r = request(
        &addr,
        "OPTIONS",
        "/v1/infer",
        &[("Origin", "https://evil.example")],
        b"",
    )
    .await;
    assert_eq!(r.status, 403);
    assert!(r.header("access-control-allow-origin").is_none());
    let mut with_origin = h.clone();
    with_origin.push(("Origin", "https://evil.example"));
    let r = request(&addr, "GET", "/v1/info", &with_origin, b"").await;
    assert_eq!(r.status, 403);
    assert!(r.header("access-control-allow-origin").is_none());
    let mut ok_origin = h.clone();
    ok_origin.push(("Origin", ORIGIN));
    let r = request(&addr, "GET", "/v1/info", &ok_origin, b"").await;
    assert_eq!(r.status, 200);
    assert_eq!(r.header("access-control-allow-origin"), Some(ORIGIN));
    // an allowed origin without the token is still 401, and the page can read why
    let r = request(&addr, "GET", "/v1/info", &[("Origin", ORIGIN)], b"").await;
    assert_eq!(r.status, 401);
    assert_eq!(r.header("access-control-allow-origin"), Some(ORIGIN));

    // 3
    let r = request(
        &addr,
        "POST",
        "/v1/infer?depth=outdoor-small-196",
        &h,
        b"not a jpeg",
    )
    .await;
    assert_eq!(
        r.status,
        500,
        "the missing network file comes before the picture is looked at: {}",
        r.text()
    );
    assert!(!r.text().contains("JPEG"));
    let r = request(&addr, "POST", "/v1/infer", &h, b"x").await;
    assert_eq!(r.status, 400);
    let r = request(&addr, "POST", "/v1/infer?depth=huge", &h, b"x").await;
    assert_eq!(r.status, 400);
    let r = request(&addr, "POST", "/v1/infer?seg=100x100", &h, b"x").await;
    assert_eq!(r.status, 400);

    // 4
    let r = request(&addr, "POST", "/v1/infer?depth=outdoor-small-196", &h, b"x").await;
    assert_eq!(r.status, 500);
    assert!(
        r.text().contains("depth_outdoor_small_196.onnx"),
        "{}",
        r.text()
    );
    assert!(r.text().contains("fetch-models.sh"), "{}", r.text());
    assert_eq!(request(&addr, "GET", "/health", &[], b"").await.status, 200);
    assert_eq!(request(&addr, "GET", "/v1/info", &h, b"").await.status, 200);
}
