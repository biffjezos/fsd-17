#!/usr/bin/env bash
# Builds the perception page's wasm to web/pkg-perception and the gzipped weights next to it.
# Needs tools/prepare_models.sh to have run, the wasm32 target, and a wasm-bindgen CLI matching crates/perception/Cargo.lock.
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

# --- the multi-threaded CPU build (nightly, build-std, shared memory, no WebGPU because wgpu types are not Send with atomics) ---
build_mt() {
  if ! rustup toolchain list | grep -q "^${FSD_NIGHTLY:-nightly}"; then
    echo "no nightly toolchain: the multi-threaded build is skipped (the page then runs single threaded)"
    return 0
  fi
  local MT_TARGET="${CARGO_TARGET_DIR:-target}-mt"
  local MT_FLAGS="-C target-feature=+atomics,+bulk-memory,+mutable-globals -C link-arg=--shared-memory -C link-arg=--import-memory -C link-arg=--max-memory=2147483648 -C link-arg=--export=__wasm_init_tls -C link-arg=--export=__tls_size -C link-arg=--export=__tls_align -C link-arg=--export=__tls_base"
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

# --- the weights the page downloads: the files the build script wrote, compressed side by side (level 6: 1.5 % bigger than level 9 and
# twice as fast; a file takes about 17 s and the four cores take four files at once) ---
find_bpk() { local f; f=$(find "$REL" -name "$1" | head -1); [ -n "$f" ] || { echo "weights file $1 not found" >&2; return 1; }; echo "$f"; }
# the four segmentation networks share one set of weights: ship one file. They differ only in the header (per-tensor ids,
# the first 26 KB); the tensor data after it must be identical, or the build fails
SEG=$(find_bpk seg_cs_192x384.bpk)
for n in 384x192 384x768 768x384; do cmp -i 32768 "$SEG" "$(dirname "$SEG")/seg_cs_$n.bpk" || { echo "segmentation weights differ between sizes ($n)"; exit 3; }; done
pids=()
for n in 196 266; do
  for scene in outdoor indoor; do
    src=$(find_bpk "metric_${scene}_$n.bpk")
    gzip -6 -n -c "$src" > "$OUT/depth_${scene}_$n.bpk.gz" & pids+=($!)
  done
done
gzip -6 -n -c "$SEG" > "$OUT/seg_cityscapes_b0.bpk.gz" & pids+=($!)
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ "$fail" = 0 ] || { echo "compressing the weights failed"; exit 4; }
# the page keeps the downloaded weights in the browser and downloads again only when this list says the file changed
# (gzip -n: no file name or time in the header, so the same weights give the same bytes)
( cd "$OUT" && { echo "{"; sha256sum *.bpk.gz | awk '{printf "%s  \"%s\": \"%s\"", (NR>1?",\n":""), $2, $1}'; echo; echo "}"; } > weights.json )
ls -la "$OUT"
