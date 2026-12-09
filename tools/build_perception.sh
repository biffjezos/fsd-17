#!/usr/bin/env bash
# Builds the perception page's wasm to web/pkg-perception and the gzipped weights next to it.
# Needs tools/prepare_models.sh to have run, the wasm32 target, and a wasm-bindgen CLI matching crates/perception/Cargo.lock.
set -euo pipefail
cd "$(dirname "$0")/../crates/perception"
cargo build --release --target wasm32-unknown-unknown
OUT=../../web/pkg-perception
mkdir -p "$OUT"
"${WASM_BINDGEN:-wasm-bindgen}" "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/birdseye_perception.wasm" --target web --out-dir "$OUT" --no-typescript
BPK=$(ls "${CARGO_TARGET_DIR:-target}"/wasm32-unknown-unknown/release/build/birdseye-perception-*/out/model/metric_outdoor_196.bpk | head -1)
gzip -9 -c "$BPK" > "$OUT/depth_outdoor_196.bpk.gz"
ls -la "$OUT"
