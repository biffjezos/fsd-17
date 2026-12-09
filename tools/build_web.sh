#!/usr/bin/env bash
# Build the recorder to web/pkg. Needs the wasm32 target and a wasm-bindgen CLI whose version matches Cargo.lock
# (set WASM_BINDGEN to its path if it is not on PATH).
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release --target wasm32-unknown-unknown -p birdseye-recorder
"${WASM_BINDGEN:-wasm-bindgen}" target/wasm32-unknown-unknown/release/birdseye_recorder.wasm --target web --out-dir web/pkg --no-typescript
ls -la web/pkg
