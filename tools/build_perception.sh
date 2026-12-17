#!/usr/bin/env bash
# Builds the perception page's wasm to web/pkg-perception and puts the network files (ONNX) and their manifest next to it.
# Needs the wasm32 target, and a wasm-bindgen CLI matching crates/perception/Cargo.lock.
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
cp ../../web/models/depth_*.onnx "$OUT/"
# an untrained network of the current shape, to download by hand (not in the manifest: the page never fetches it)
cp ../../web/trained/fsd-cleaning-network-random.fsdclean "$OUT/"
# the same, wider (32/64/96/128 channels), for the bigger depth networks: to train on the server
cp ../../web/trained/fsd-cleaning-unet-wide-random.fsdclean "$OUT/"
# The depth networks' weights are NOT stored with the page either: the graph files above name the published checkpoint they need
# (`fsd.weights`), and the manifest says where that file is (Hugging Face, pinned revision) and which sha256 to expect. The Base weights are
# CC-BY-NC (not for commercial use): the page downloads them only when the user chooses that size, and nothing of them is in this repository.
HF=https://huggingface.co/depth-anything
DA_OUT_S="$HF/Depth-Anything-V2-Metric-Outdoor-Small-hf/resolve/fd2c22027eaf20374204f14099b8341e1925ad39/model.safetensors"
DA_IN_S="$HF/Depth-Anything-V2-Metric-Indoor-Small-hf/resolve/8078d68a9c75a972131914f6afd0c1723be0da7f/model.safetensors"
DA_OUT_B="$HF/Depth-Anything-V2-Metric-Outdoor-Base-hf/resolve/5b575fded0346068343a6d96d0ce3ab6dbc9fb49/model.safetensors"
DA_IN_B="$HF/Depth-Anything-V2-Metric-Indoor-Base-hf/resolve/c6d9784685727bfc6d0a7b5452ce94afaee1e7f5/model.safetensors"
DA_OUT_L="$HF/Depth-Anything-V2-Metric-Outdoor-Large-hf/resolve/4eab4cf1983c2801c515804005214de56a4b67cc/model.safetensors"
DA_IN_L="$HF/Depth-Anything-V2-Metric-Indoor-Large-hf/resolve/d2fc6a93601aabb1139a3bf0ebfcb4e89c67817f/model.safetensors"
# The segmentation network is NOT served from here: the page downloads it from its original source (Hugging Face, pinned revision), and the
# manifest only says where and which sha256 to expect. Only networks we made ourselves are stored with the page.
SEG_REV=64e537ca2bf6bf2afc13727ee6bb61cfca9e1048
SEG_SHA=142427caa45a47d57d5bd23b62c3bfc852fa7df0c6c2291c5ef34f581fa406bf
SEG_URL="https://huggingface.co/Xenova/segformer-b0-finetuned-cityscapes-1024-1024/resolve/$SEG_REV/onnx/model.onnx"
( cd "$OUT" && { echo "{"; for f in depth_*.onnx; do printf '  "%s": "%s",\n' "$f" "$(sha256sum "$f" | cut -d' ' -f1)"; done
    printf '  "depth_anything_v2_metric_outdoor_small.safetensors": {"sha256": "ad065c77a7421ca55159a1f0db9433397a607690f2d76bb8a6fc54b1be7a3124", "bytes": 99173660, "url": "%s"},\n' "$DA_OUT_S"
    printf '  "depth_anything_v2_metric_indoor_small.safetensors": {"sha256": "e990eb82fbf11b05b7813261196a2b841bdcf5a05f64396724a8987fa90504a3", "bytes": 99173660, "url": "%s"},\n' "$DA_IN_S"
    printf '  "depth_anything_v2_metric_outdoor_base.safetensors": {"sha256": "1f2e9ed13ee39126686994669f8d1bfd9cd8f093a4d2a0891e5a0e5263b480c9", "bytes": 389916980, "url": "%s"},\n' "$DA_OUT_B"
    printf '  "depth_anything_v2_metric_indoor_base.safetensors": {"sha256": "8b902f5d9a8c8a9520f3a8c6a00afe442b464eff5aaf0cb405d1da721cd9f79f", "bytes": 389916980, "url": "%s"},\n' "$DA_IN_B"
    printf '  "depth_anything_v2_metric_outdoor_large.safetensors": {"sha256": "15f7de4b22f1b1194847ea694ee9ed6395563ba5cd52b70b87901f183c232c9a", "bytes": 1341322868, "url": "%s"},\n' "$DA_OUT_L"
    printf '  "depth_anything_v2_metric_indoor_large.safetensors": {"sha256": "04d3295ff4f9cbee72b8998a85930fe870b45ba4431e7af47415fbded02388ca", "bytes": 1341322868, "url": "%s"},\n' "$DA_IN_L"
    printf '  "segformer_cityscapes_b0.onnx": {"sha256": "%s", "bytes": 15200774, "url": "%s"}\n' "$SEG_SHA" "$SEG_URL"; echo "}"; } > weights.json )
ls -la "$OUT"
