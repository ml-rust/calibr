#!/usr/bin/env bash
set -euo pipefail

out_dir="${1:-screenshots}"
cargo run --release -p calibr-app --bin calibr-screenshots -- --out-dir "$out_dir"
