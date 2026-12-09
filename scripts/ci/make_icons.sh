#!/usr/bin/env bash
# Render packaging/icons/calibr.svg into a platform icon.
#
# Usage: make_icons.sh icns|ico [output]
#   icns  macOS bundle icon (needs rsvg-convert and iconutil)
#   ico   Windows icon (needs rsvg-convert and ImageMagick)
# Default output: packaging/icons/calibr.<format>
set -euo pipefail

format="${1:?usage: make_icons.sh icns|ico [output]}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
svg="${repo_root}/packaging/icons/calibr.svg"
out="${2:-${repo_root}/packaging/icons/calibr.${format}}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

command -v rsvg-convert >/dev/null 2>&1 || {
  echo "rsvg-convert not found (install librsvg)" >&2
  exit 1
}

render() {
  rsvg-convert --width "$1" --height "$1" --keep-aspect-ratio --format png --output "$2" "$svg"
}

case "$format" in
  icns)
    iconset="${work}/calibr.iconset"
    mkdir -p "$iconset"
    for size in 16 32 128 256 512; do
      render "$size" "${iconset}/icon_${size}x${size}.png"
      render "$((size * 2))" "${iconset}/icon_${size}x${size}@2x.png"
    done
    iconutil --convert icns --output "$out" "$iconset"
    ;;
  ico)
    if command -v magick >/dev/null 2>&1; then
      im=(magick)
    elif command -v convert >/dev/null 2>&1; then
      im=(convert)
    else
      echo "ImageMagick not found" >&2
      exit 1
    fi
    pngs=()
    for size in 16 24 32 48 64 128 256; do
      render "$size" "${work}/icon_${size}.png"
      pngs+=("${work}/icon_${size}.png")
    done
    "${im[@]}" "${pngs[@]}" "$out"
    ;;
  *)
    echo "unknown icon format: ${format}" >&2
    exit 2
    ;;
esac

echo "Wrote ${out}"
