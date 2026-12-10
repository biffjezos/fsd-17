#!/usr/bin/env bash
# Builds the perception page's wasm to web/pkg-perception and the gzipped weights next to it.
# Needs tools/prepare_models.sh to have run, the wasm32 target, and a wasm-bindgen CLI matching crates/perception/Cargo.lock.
set -euo pipefail
cd "$(dirname "$0")/../crates/perception"
FSD_COMMIT="$(git rev-parse --short=7 HEAD)"
[ -n "$(git status --porcelain --untracked-files=no)" ] && FSD_COMMIT="$FSD_COMMIT+dirty"
export FSD_COMMIT
cargo build --release --target wasm32-unknown-unknown
OUT=../../web/pkg-perception
mkdir -p "$OUT"
"${WASM_BINDGEN:-wasm-bindgen}" "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/birdseye_perception.wasm" --target web --out-dir "$OUT" --no-typescript
# wasm-opt (binaryen) -O3 when available: measured 26 MB -> 12.8 MB, identical depth and segmentation output, depth about 6 % faster
if [ -n "${WASM_OPT:-}" ] || command -v wasm-opt >/dev/null; then
  "${WASM_OPT:-wasm-opt}" -O3 --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals --enable-simd --enable-reference-types --enable-multivalue \
    "$OUT/birdseye_perception_bg.wasm" -o "$OUT/birdseye_perception_bg.wasm.opt" && mv "$OUT/birdseye_perception_bg.wasm.opt" "$OUT/birdseye_perception_bg.wasm"
else
  echo "wasm-opt not found: the wasm stays unoptimised (set WASM_OPT or install binaryen)"
fi
REL="${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release"
WOPT_FLAGS="--enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals --enable-simd --enable-reference-types --enable-multivalue"
# --- the multi-threaded CPU build (nightly, build-std, shared memory, no WebGPU because wgpu types are not Send with atomics) ---
if rustup toolchain list | grep -q "^${FSD_NIGHTLY:-nightly}"; then
  MT_TARGET="${CARGO_TARGET_DIR:-target}-mt"
  MT_FLAGS="-C target-feature=+atomics,+bulk-memory,+mutable-globals -C link-arg=--shared-memory -C link-arg=--import-memory -C link-arg=--max-memory=2147483648 -C link-arg=--export=__wasm_init_tls -C link-arg=--export=__tls_size -C link-arg=--export=__tls_align -C link-arg=--export=__tls_base"
  CARGO_TARGET_DIR="$MT_TARGET" RUSTFLAGS="$MT_FLAGS" cargo "+${FSD_NIGHTLY:-nightly}" build --release --target wasm32-unknown-unknown --no-default-features --features threads -Z build-std=std,panic_abort
  MT_OUT=../../web/pkg-mt
  rm -rf "$MT_OUT"; mkdir -p "$MT_OUT"
  "${WASM_BINDGEN:-wasm-bindgen}" "$MT_TARGET/wasm32-unknown-unknown/release/birdseye_perception.wasm" --target web --out-dir "$MT_OUT" --no-typescript
  # the rayon worker imports the package by directory name, which a plain static server cannot serve: name the file
  sed -i "s#import('../../..')#import('../../../birdseye_perception.js')#" "$MT_OUT"/snippets/*/src/workerHelpers.js
  if [ -n "${WASM_OPT:-}" ] || command -v wasm-opt >/dev/null; then
    "${WASM_OPT:-wasm-opt}" -O3 --enable-threads $WOPT_FLAGS "$MT_OUT/birdseye_perception_bg.wasm" -o "$MT_OUT/o.wasm" && mv "$MT_OUT/o.wasm" "$MT_OUT/birdseye_perception_bg.wasm"
  fi
else
  echo "no nightly toolchain: the multi-threaded build is skipped (the page then runs single threaded)"
fi
# --- the service worker (Rust, standalone crate) ---
SW_TARGET="$(realpath -m "${CARGO_TARGET_DIR:-target}")-sw"
( cd ../sw && cargo build --release --target wasm32-unknown-unknown --target-dir "$SW_TARGET" \
  && mkdir -p ../../web/pkg-sw \
  && "${WASM_BINDGEN:-wasm-bindgen}" "$SW_TARGET/wasm32-unknown-unknown/release/fsd_sw.wasm" --target no-modules --out-dir ../../web/pkg-sw --no-typescript )
BPK=$(find "$REL" -name metric_outdoor_196.bpk | head -1)
if [ -z "$BPK" ]; then echo "weights file metric_outdoor_196.bpk not found; files named metric_outdoor_196.* :"; find . "$REL" -name 'metric_outdoor_196*' -ls; exit 2; fi
gzip -9 -c "$BPK" > "$OUT/depth_outdoor_196.bpk.gz"
BPK2=$(find "$REL" -name metric_outdoor_266.bpk | head -1)
[ -n "$BPK2" ] || { echo "weights file metric_outdoor_266.bpk not found"; exit 2; }
gzip -9 -c "$BPK2" > "$OUT/depth_outdoor_266.bpk.gz"
for n in 196 266; do
  BPKI=$(find "$REL" -name metric_indoor_$n.bpk | head -1)
  [ -n "$BPKI" ] || { echo "weights file metric_indoor_$n.bpk not found"; exit 2; }
  gzip -9 -c "$BPKI" > "$OUT/depth_indoor_$n.bpk.gz"
done
# the four segmentation networks share one set of weights: ship one file. They differ only in the header (per-tensor ids,
# the first 26 KB); the tensor data after it must be identical, or the build fails
SEG=$(find "$REL" -name seg_cs_192x384.bpk | head -1)
for n in 384x192 384x768 768x384; do cmp -i 32768 "$SEG" "$(dirname "$SEG")/seg_cs_$n.bpk" || { echo "segmentation weights differ between sizes ($n)"; exit 3; }; done
gzip -9 -c "$SEG" > "$OUT/seg_cityscapes_b0.bpk.gz"
ls -la "$OUT"
