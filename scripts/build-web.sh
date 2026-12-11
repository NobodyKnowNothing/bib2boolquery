#!/usr/bin/env bash
# Build the WebAssembly package served by the static site (pkg/).
# Needs: rustup target wasm32-unknown-unknown, wasm-bindgen-cli 0.2.100
#   rustup target add wasm32-unknown-unknown
#   cargo install wasm-bindgen-cli --version 0.2.100
# Optional: wasm-opt (binaryen) for a smaller .wasm.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/rust"
cargo rustc --release --target wasm32-unknown-unknown --lib --crate-type cdylib
wasm-bindgen --target web --no-typescript --out-dir "$ROOT/pkg" \
  target/wasm32-unknown-unknown/release/bib2boolsearch.wasm
if command -v wasm-opt >/dev/null 2>&1; then
  wasm-opt -O3 --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
    --enable-mutable-globals --enable-reference-types \
    "$ROOT/pkg/bib2boolsearch_bg.wasm" -o "$ROOT/pkg/bib2boolsearch_bg.wasm"
fi
ls -l "$ROOT/pkg"
