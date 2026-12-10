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
BPK=$(find "$REL" -name metric_outdoor_196.bpk | head -1)
if [ -z "$BPK" ]; then echo "weights file metric_outdoor_196.bpk not found; files named metric_outdoor_196.* :"; find . "$REL" -name 'metric_outdoor_196*' -ls; exit 2; fi
gzip -9 -c "$BPK" > "$OUT/depth_outdoor_196.bpk.gz"
BPK2=$(find "$REL" -name metric_outdoor_266.bpk | head -1)
[ -n "$BPK2" ] || { echo "weights file metric_outdoor_266.bpk not found"; exit 2; }
gzip -9 -c "$BPK2" > "$OUT/depth_outdoor_266.bpk.gz"
# the four segmentation networks share one set of weights: ship one file. They differ only in the header (per-tensor ids,
# the first 26 KB); the tensor data after it must be identical, or the build fails
SEG=$(find "$REL" -name seg_cs_192x384.bpk | head -1)
for n in 384x192 384x768 768x384; do cmp -i 32768 "$SEG" "$(dirname "$SEG")/seg_cs_$n.bpk" || { echo "segmentation weights differ between sizes ($n)"; exit 3; }; done
gzip -9 -c "$SEG" > "$OUT/seg_cityscapes_b0.bpk.gz"
ls -la "$OUT"
