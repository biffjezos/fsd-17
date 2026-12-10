#!/usr/bin/env bash
# Ego-motion (plan step 3) against the rendered walk clips with EXACT camera motion and depth.
#   tools/check_ego_oracle.sh <scratch dir>          renders the clips (needs python3 + numpy + ffmpeg), runs the oracle with exact depth variants
#   NET=1 tools/check_ego_oracle.sh <scratch dir>    additionally runs the REAL depth network on every frame first (needs web/pkg-mt or pkg-perception
#                                                    built with tools/build_perception.sh, node + playwright; about 2 minutes per clip) and scores the
#                                                    estimator with that depth
# Environment of the oracle: ONLY=<clip> REL_ERR=<x> STRIDE=<k> PRIOR=1 STEPS=1 DIAG=1 (see crates/core/src/bin/ego_oracle.rs).
set -eu
D="${1:?scratch directory}"
cd "$(dirname "$0")/.."
[ -f "$D/walk_straight/meta.json" ] || DUMP=1 python3 tools/make_walk_videos.py "$D"
cargo build --release -p birdseye-core --bin ego_oracle
if [ -n "${NET:-}" ]; then
  [ -f "$D/walk_straight/depthnet.f32" ] || node tools/dump_net_depth.mjs "$D"
  ./target/release/ego_oracle "$D" --check
else
  ./target/release/ego_oracle "$D" --check
fi
