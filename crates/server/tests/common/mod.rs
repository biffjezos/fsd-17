//! A server in the test's own process on a free port, and a bare HTTP/1.1 client (no dependency, `Connection: close`).
#![allow(dead_code)]
use fsd_server::http::{self, App};
use fsd_server::service::Service;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

pub const TOKEN: &str = "0123456789abcdef0123456789abcdef-test-token";
pub const ORIGIN: &str = "https://page.example";

pub struct Reply {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Reply {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

pub async fn serve(backend: &str, models: &str) -> String {
    serve_with(backend, models, None).await
}

pub async fn serve_with(
    backend: &str,
    models: &str,
    trainer: Option<Arc<fsd_server::trainer::Trainer>>,
) -> String {
    let b = fsd_server::backend::open(backend).expect("backend");
    let service = Service::new(b, models.into(), 1);
    let app = Arc::new(App {
        service,
        token: TOKEN.into(),
        origins: vec![ORIGIN.into()],
        max_body: 8 << 20,
        trainer,
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, http::router(app)).await.unwrap();
    });
    format!("127.0.0.1:{}", addr.port())
}

pub async fn request(
    addr: &str,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> Reply {
    let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
    let mut head = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (k, v) in headers {
        head += &format!("{k}: {v}\r\n");
    }
    head += "\r\n";
    s.write_all(head.as_bytes()).await.unwrap();
    // a server that refuses at once (bad id, no checksum) may close before the whole body is sent: its answer is still read below
    let _ = s.write_all(body).await;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).await.unwrap();
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("a response");
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let mut lines = head.lines();
    let status = lines
        .next()
        .unwrap()
        .split(' ')
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
        .collect();
    Reply {
        status,
        headers,
        body: raw[split + 4..].to_vec(),
    }
}
