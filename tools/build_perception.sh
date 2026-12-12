#!/usr/bin/env bash
# Builds the perception page's wasm to web/pkg-perception and puts the network files (ONNX) and their manifest next to it.
# Needs tools/prepare_models.sh to have run (the segmentation model), the wasm32 target, and a wasm-bindgen CLI matching crates/perception/Cargo.lock.
set -euo pipefail
cd "$(dirname "$0")/../crates/perception"
FSD_COMMIT="$(git rev-parse --short=7 HEAD)"
[ -n "$(git status --porcelain --untracked-files=no)" ] && FSD_COMMIT="$FSD_COMMIT+dirty"
export FSD_COMMIT
OUT=../../web/pkg-perception
mkdir -p "$OUT"
BINDGEN="${WASM_BINDGEN:-wasm-bindgen}"
WOPT="${WASM_OPT:-$(command -v wasm-opt || true)}"
REL="${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release"
WOPT_FLAGS="--enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals --enable-simd --enable-reference-types --enable-multivalue"
[ -n "$WOPT" ] || echo "wasm-opt not found: the wasm stays unoptimised (set WASM_OPT or install binaryen)"

# The three wasm builds have their own target directories and their own copy of the generated networks (build.rs writes under OUT_DIR),
# so they run side by side: the link step of each (whole-program optimisation) uses one core only.

# --- the single-thread build with WebGPU ---
build_st() {
  cargo build --release --target wasm32-unknown-unknown
  "$BINDGEN" "$REL/birdseye_perception.wasm" --target web --out-dir "$OUT" --no-typescript
  # wasm-opt (binaryen) -O3: measured 26 MB -> 12.8 MB, identical depth and segmentation output, depth about 6 % faster
  if [ -n "$WOPT" ]; then
    "$WOPT" -O3 $WOPT_FLAGS "$OUT/birdseye_perception_bg.wasm" -o "$OUT/birdseye_perception_bg.wasm.opt" && mv "$OUT/birdseye_perception_bg.wasm.opt" "$OUT/birdseye_perception_bg.wasm"
  fi
}

# --- the multi-threaded CPU build: the page's CPU worker (web/cpu.js loads it). Nightly, build-std, shared memory, no WebGPU because wgpu types are not Send with atomics ---
build_mt() {
  if ! rustup toolchain list | grep -q "^${FSD_NIGHTLY:-nightly}"; then
    echo "no nightly toolchain (${FSD_NIGHTLY:-nightly}): the multi-threaded build, which is the page's CPU worker, cannot be made"
    return 1
  fi
  local MT_TARGET="${CARGO_TARGET_DIR:-target}-mt"
  local MT_FLAGS="-C target-feature=+atomics,+bulk-memory,+mutable-globals,+simd128 -C link-arg=--shared-memory -C link-arg=--import-memory -C link-arg=--max-memory=2147483648 -C link-arg=--export=__wasm_init_tls -C link-arg=--export=__tls_size -C link-arg=--export=__tls_align -C link-arg=--export=__tls_base"
  CARGO_TARGET_DIR="$MT_TARGET" RUSTFLAGS="$MT_FLAGS" cargo "+${FSD_NIGHTLY:-nightly}" build --release --target wasm32-unknown-unknown --no-default-features --features threads -Z build-std=std,panic_abort
  local MT_OUT=../../web/pkg-mt
  rm -rf "$MT_OUT"; mkdir -p "$MT_OUT"
  "$BINDGEN" "$MT_TARGET/wasm32-unknown-unknown/release/birdseye_perception.wasm" --target web --out-dir "$MT_OUT" --no-typescript
  # the rayon worker imports the package by directory name, which a plain static server cannot serve: name the file
  sed -i "s#import('../../..')#import('../../../birdseye_perception.js')#" "$MT_OUT"/snippets/*/src/workerHelpers.js
  if [ -n "$WOPT" ]; then
    "$WOPT" -O3 --enable-threads $WOPT_FLAGS "$MT_OUT/birdseye_perception_bg.wasm" -o "$MT_OUT/o.wasm" && mv "$MT_OUT/o.wasm" "$MT_OUT/birdseye_perception_bg.wasm"
  fi
}

# --- the service worker (Rust, standalone crate) ---
build_sw() {
  local SW_TARGET
  SW_TARGET="$(realpath -m "${CARGO_TARGET_DIR:-target}")-sw"
  ( cd ../sw && cargo build --release --target wasm32-unknown-unknown --target-dir "$SW_TARGET" \
    && mkdir -p ../../web/pkg-sw \
    && "$BINDGEN" "$SW_TARGET/wasm32-unknown-unknown/release/fsd_sw.wasm" --target no-modules --out-dir ../../web/pkg-sw --no-typescript )
}

# run the three builds side by side and fail if any of them fails
pids=()
build_st & pids+=($!)
build_mt & pids+=($!)
build_sw & pids+=($!)
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ "$fail" = 0 ] || { echo "a wasm build failed"; exit 1; }

# --- the networks the page downloads: the ONNX files themselves (the page reads and plans them; fp16 weights are widened to fp32 when they
# are loaded, so no conversion step exists), and a manifest with their sha256 so the page keeps them in the browser and downloads again
# only when the file changed ---
cp ../../web/models/metric_outdoor_196.onnx ../../web/models/metric_outdoor_266.onnx ../../web/models/metric_indoor_196.onnx ../../web/models/metric_indoor_266.onnx ../../web/models/metric_outdoor_518.onnx ../../web/models/metric_indoor_518.onnx "$OUT/"
cp model/segformer_cityscapes_b0.onnx "$OUT/"
( cd "$OUT" && { echo "{"; sha256sum *.onnx | awk '{printf "%s  \"%s\": \"%s\"", (NR>1?",\n":""), $2, $1}'; echo; echo "}"; } > weights.json )
ls -la "$OUT"
