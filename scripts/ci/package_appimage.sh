#!/usr/bin/env bash
# Build dist/calibr-<VERSION>-linux-x86_64.AppImage from release binaries.
#
# Env: TARGET (Rust target triple), VERSION (release version without "v").
#
# The AppImage bundles only Calibr itself; the GPU stack (Vulkan loader, Mesa
# or vendor drivers) comes from the host, so build on the oldest supported
# glibc (ubuntu-22.04). Run the CLI with `Calibr.AppImage --cli --version`.
set -euo pipefail

: "${TARGET:?TARGET is required}"
: "${VERSION:?VERSION is required}"

# Pinned tool downloads. Bump URL and sha256 together.
APPIMAGETOOL_URL="https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage"
APPIMAGETOOL_SHA256="ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0"
RUNTIME_URL="https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64"
RUNTIME_SHA256="2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

bin_dir="target/${TARGET}/release"
out="dist/calibr-${VERSION}-linux-x86_64.AppImage"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

fetch() {
  local url="$1" sha="$2" dest="$3"
  curl --proto '=https' --tlsv1.2 -fsSL --retry 3 -o "$dest" "$url"
  echo "${sha}  ${dest}" | sha256sum --check --strict -
}

fetch "$APPIMAGETOOL_URL" "$APPIMAGETOOL_SHA256" "${work}/appimagetool"
fetch "$RUNTIME_URL" "$RUNTIME_SHA256" "${work}/runtime-x86_64"
chmod 0755 "${work}/appimagetool"

appdir="${work}/Calibr.AppDir"
mkdir -p \
  "${appdir}/usr/bin" \
  "${appdir}/usr/share/applications" \
  "${appdir}/usr/share/mime/packages" \
  "${appdir}/usr/share/icons/hicolor/scalable/apps" \
  "${appdir}/usr/share/doc/calibr"

install -m 0755 "${bin_dir}/calibr-app" "${appdir}/usr/bin/calibr-app"
install -m 0755 "${bin_dir}/calibr" "${appdir}/usr/bin/calibr"
install -m 0644 packaging/linux/calibr.desktop "${appdir}/usr/share/applications/calibr.desktop"
install -m 0644 packaging/linux/calibr-mime.xml "${appdir}/usr/share/mime/packages/calibr-mime.xml"
install -m 0644 packaging/icons/calibr.svg "${appdir}/usr/share/icons/hicolor/scalable/apps/calibr.svg"
install -m 0644 LICENSE "${appdir}/usr/share/doc/calibr/LICENSE"
install -m 0644 crates/calibr-app/assets/fonts/ORLO-OFL.txt "${appdir}/usr/share/doc/calibr/ORLO-OFL.txt"
install -m 0644 crates/calibr-app/assets/fonts/JETBRAINSMONO-OFL.txt "${appdir}/usr/share/doc/calibr/JETBRAINSMONO-OFL.txt"

# appimagetool reads the desktop entry and icon from the AppDir root.
install -m 0644 packaging/linux/calibr.desktop "${appdir}/calibr.desktop"
install -m 0644 packaging/icons/calibr.svg "${appdir}/calibr.svg"
ln -s calibr.svg "${appdir}/.DirIcon"

cat >"${appdir}/AppRun" <<'EOF'
#!/bin/sh
# `--cli` as the first argument runs the headless `calibr` CLI instead of the studio.
HERE="$(dirname "$(readlink -f "$0")")"
if [ "${1:-}" = "--cli" ]; then
  shift
  exec "$HERE/usr/bin/calibr" "$@"
fi
exec "$HERE/usr/bin/calibr-app" "$@"
EOF
chmod 0755 "${appdir}/AppRun"

mkdir -p dist
ARCH=x86_64 "${work}/appimagetool" --appimage-extract-and-run \
  --no-appstream \
  --runtime-file "${work}/runtime-x86_64" \
  "$appdir" "$out"

# Smoke test without FUSE: extract to a temp dir and run the bundled CLI.
version_output="$("./${out}" --appimage-extract-and-run --cli --version)"
echo "$version_output"
case "$version_output" in
  *"${VERSION%%-*}"*) ;;
  *)
    echo "AppImage smoke test: unexpected version output" >&2
    exit 1
    ;;
esac
