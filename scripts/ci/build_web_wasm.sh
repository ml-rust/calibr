#!/usr/bin/env bash
# Build the calibr-web WASM bundle and static HTML shell for web deployment.
#
#   scripts/ci/build_web_wasm.sh [out_dir]
#
# Outputs index.html, worker.js, and pkg/ into out_dir (default: dist/calibr-web).

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT_DIR"

OUT_DIR="${1:-${CALIBR_WEB_OUT_DIR:-dist/calibr-web}}"
PKG_DIR="$OUT_DIR/pkg"

if ! command -v wasm-bindgen >/dev/null 2>&1; then
    echo "error: wasm-bindgen CLI not found on PATH (install with: cargo install wasm-bindgen-cli)" >&2
    exit 1
fi

if [[ -n "${CARGO_TARGET_DIR:-}" ]]; then
    TARGET_DIR="$CARGO_TARGET_DIR"
elif command -v jq >/dev/null 2>&1; then
    TARGET_DIR="$(cargo metadata --no-deps --format-version=1 | jq -r '.target_directory')"
elif command -v python3 >/dev/null 2>&1; then
    TARGET_DIR="$(cargo metadata --no-deps --format-version=1 | python3 -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')"
else
    TARGET_DIR="$ROOT_DIR/target"
fi

RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+simd128" \
    cargo build -p calibr-web --target wasm32-unknown-unknown --release

WASM_PATH="$TARGET_DIR/wasm32-unknown-unknown/release/calibr_web.wasm"
if [[ ! -f "$WASM_PATH" ]]; then
    echo "error: expected compiled wasm artifact at $WASM_PATH" >&2
    exit 1
fi

mkdir -p "$PKG_DIR"
wasm-bindgen \
    --target web \
    --no-typescript \
    --out-dir "$PKG_DIR" \
    "$WASM_PATH"

cp crates/calibr-web/web/index.html "$OUT_DIR/index.html"
cp crates/calibr-web/web/worker.js "$OUT_DIR/worker.js"

if command -v wasm-opt >/dev/null 2>&1; then
    wasm-opt -O3 --enable-simd \
        --enable-bulk-memory \
        --enable-nontrapping-float-to-int \
        --enable-sign-ext \
        --enable-mutable-globals \
        --enable-reference-types \
        --enable-multivalue \
        -o "$PKG_DIR/calibr_web_bg.opt.wasm" \
        "$PKG_DIR/calibr_web_bg.wasm"
    mv "$PKG_DIR/calibr_web_bg.opt.wasm" "$PKG_DIR/calibr_web_bg.wasm"
fi

echo "Built calibr-web WASM bundle in $OUT_DIR"
