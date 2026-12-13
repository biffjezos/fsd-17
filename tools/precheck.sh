#!/bin/bash
# Runs what CI runs, here, before any push (Biff, 13 Dec 2026: cargo runs in my environment, not in the repository's CI).
# The sandbox's clippy is older than CI's: a pass here does not promise a green CI, but a failure here is a certain red one.
set -eu
cd "$(dirname "$0")/.."
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --target wasm32-unknown-unknown -p birdseye-recorder -- -D warnings
cargo test --workspace
(cd crates/server && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test)
(cd crates/cudatrain && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --release)
(cd crates/perception && cargo clippy --target wasm32-unknown-unknown -- -D warnings)
node tools/check_ui_text.mjs
echo "precheck ok"
