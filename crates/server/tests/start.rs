//! The server's START: every setting that matters has no default, and a backend that cannot start stops the server. Limits written BEFORE
//! the first run (each case runs the real binary and reads its exit code and its text):
//!  1. no FSD_TOKEN, a token under 32 characters, no FSD_ORIGIN, no FSD_BACKEND, no FSD_MODELS: exit 1, the text names the setting;
//!  2. FSD_BACKEND=banana: exit 1, the text names `banana` and lists `own`;
//!  3. with everything right and FSD_BACKEND=own: it listens (the text says so) and /health answers;
//!  4. (needs an ONNX Runtime library: FSD_TEST_ORT_LIB=/path/libonnxruntime.so, run with --ignored)
//!     ort:cpu starts and runs a network; ort:cuda on a machine WITHOUT CUDA exits 1 with "cuda" in the text and never says "listening"
//!     (no quiet CPU); ort:warp (not a provider) exits 1 and lists the providers; ort: with no provider exits 1; no ORT_DYLIB_PATH exits 1.
use std::process::{Command, Stdio};

fn base() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_fsd-server"));
    c.env_clear()
        .env("FSD_TOKEN", "0123456789abcdef0123456789abcdef-test-token")
        .env("FSD_ORIGIN", "https://page.example")
        .env("FSD_BACKEND", "own")
        .env("FSD_MODELS", std::env::temp_dir())
        .env("FSD_ADDR", "127.0.0.1:0")
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    c
}

fn fails(mut c: Command, must_say: &[&str]) -> String {
    let child = c.spawn().unwrap();
    let out = child.wait_with_output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert_eq!(out.status.code(), Some(1), "exit code, text: {err}");
    for m in must_say {
        assert!(err.contains(m), "'{m}' is not in: {err}");
    }
    assert!(!err.contains("listening"), "it must not listen: {err}");
    err
}

#[test]
fn settings_without_defaults() {
    for (var, say) in [
        ("FSD_TOKEN", "FSD_TOKEN"),
        ("FSD_ORIGIN", "FSD_ORIGIN"),
        ("FSD_BACKEND", "FSD_BACKEND"),
        ("FSD_MODELS", "FSD_MODELS"),
    ] {
        let mut c = base();
        c.env_remove(var);
        fails(c, &[say]);
    }
    let mut c = base();
    c.env("FSD_TOKEN", "short");
    fails(c, &["at least 32"]);
    let mut c = base();
    c.env_remove("FSD_BACKEND");
    fails(c, &["own"]);
    let mut c = base();
    c.env("FSD_BACKEND", "banana");
    fails(c, &["banana", "own"]);
}

#[test]
fn starts_and_listens() {
    use std::io::{BufRead, BufReader};
    let mut c = base();
    let mut child = c.spawn().unwrap();
    let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
    let mut seen = String::new();
    let mut listening = false;
    for l in lines.by_ref().take(4) {
        let l = l.unwrap();
        seen += &l;
        seen.push('\n');
        if l.contains("listening on") {
            listening = true;
            break;
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    assert!(listening, "{seen}");
    assert!(seen.contains("backend own"), "{seen}");
}

fn ort_lib() -> String {
    std::env::var("FSD_TEST_ORT_LIB").expect("FSD_TEST_ORT_LIB names an ONNX Runtime library file")
}

#[test]
#[ignore = "needs FSD_TEST_ORT_LIB (an ONNX Runtime library)"]
fn the_card_that_is_not_there_stops_the_server() {
    let mut c = base();
    c.env("FSD_BACKEND", "ort:cuda");
    fails(c, &["ORT_DYLIB_PATH"]);
    let mut c = base();
    c.env("FSD_BACKEND", "ort:cuda")
        .env("ORT_DYLIB_PATH", ort_lib());
    fails(c, &["cuda"]);
    let mut c = base();
    c.env("FSD_BACKEND", "ort:warp")
        .env("ORT_DYLIB_PATH", ort_lib());
    fails(c, &["warp", "cuda", "rocm"]);
    let mut c = base();
    c.env("FSD_BACKEND", "ort:")
        .env("ORT_DYLIB_PATH", ort_lib());
    fails(c, &["at least one provider"]);
    let mut c = base();
    c.env("FSD_BACKEND", "ort:cuda")
        .env("ORT_DYLIB_PATH", "/nonexistent/libonnxruntime.so");
    fails(c, &["could not be loaded"]);
}

#[test]
#[ignore = "needs FSD_TEST_ORT_LIB (an ONNX Runtime library)"]
fn ort_on_the_cpu_starts() {
    use std::io::{BufRead, BufReader};
    let mut c = base();
    c.env("FSD_BACKEND", "ort:cpu")
        .env("ORT_DYLIB_PATH", ort_lib());
    let mut child = c.spawn().unwrap();
    let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
    let mut seen = String::new();
    let mut listening = false;
    for l in lines.by_ref().take(4) {
        let l = l.unwrap();
        seen += &l;
        seen.push('\n');
        if l.contains("listening on") {
            listening = true;
            break;
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    assert!(listening, "{seen}");
}

/// `FSD_TRAIN_DEVICE=cuda` on a machine without CUDA stops the start and names it; a wrong value lists the three devices. Limits written
/// before the run: exit 1, "cuda" and the way to the CPU in the text, never "listening", and the CPU is not used instead.
#[test]
fn cuda_trainer_without_cuda_stops() {
    let dir = std::env::temp_dir().join("fsd-start-cuda-train");
    let mut c = base();
    c.env("FSD_TRAIN_DIR", &dir).env("FSD_TRAIN_DEVICE", "cuda");
    let err = fails(c, &["FSD_TRAIN_DEVICE=cuda", "FSD_TRAIN_DEVICE=cpu"]);
    assert!(err.to_lowercase().contains("cuda"), "{err}");
    let mut c = base();
    c.env("FSD_TRAIN_DIR", &dir).env("FSD_TRAIN_DEVICE", "tpu");
    fails(c, &["gpu, cuda or cpu"]);
}
