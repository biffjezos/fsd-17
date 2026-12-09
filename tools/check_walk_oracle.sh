#!/usr/bin/env bash
# Replay against the rendered walk clips with known camera motion (tools/make_walk_videos.py). Needs web/pkg built (tools/build_web.sh).
#   tools/check_walk_oracle.sh <dir with the clips>
set -u
D="${1:?directory made by tools/make_walk_videos.py}"
cd "$(dirname "$0")/.."
bad=0
check() { # clip, expected yaw, expected pitch, tolerance (degrees, net over 10 s)
  echo "== $1"
  node tools/test_replay.mjs "$D/$1.mp4" - "$2" "$4" "$3" | grep -E "PASS|FAIL|forward" || true
  node tools/test_replay.mjs "$D/$1.mp4" - "$2" "$4" "$3" >/dev/null 2>&1 || bad=1
}
check walk_straight 0 0 4
check walk_down 0 0 4
check walk_side 0 0 4
check walk_pan 60 0 5
check pan_only 60 0 5
check walk_sway 0 0 15
check flat_wall 0 0 15   # known limit: one flat surface makes rotation and forward motion ambiguous (error about 11-14 deg over 10 s)
[ $bad = 0 ] && echo "ALL PASS" || { echo "SOME FAILED"; exit 1; }
