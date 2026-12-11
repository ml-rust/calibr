#!/usr/bin/env bash
# Build dist/calibr-<VERSION>-linux-x86_64.deb from release binaries.
#
# Env: TARGET (Rust target triple), VERSION (release version without "v").
set -euo pipefail

: "${TARGET:?TARGET is required}"
: "${VERSION:?VERSION is required}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

bin_dir="target/${TARGET}/release"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
root="${work}/deb_root"

mkdir -p dist \
  "${root}/DEBIAN" \
  "${root}/usr/bin" \
  "${root}/usr/share/applications" \
  "${root}/usr/share/mime/packages" \
  "${root}/usr/share/icons/hicolor/scalable/apps" \
  "${root}/usr/share/doc/calibr"

install -m 0755 "${bin_dir}/calibr-app" "${root}/usr/bin/calibr-app"
install -m 0755 "${bin_dir}/calibr" "${root}/usr/bin/calibr"
install -m 0644 packaging/linux/calibr.desktop "${root}/usr/share/applications/calibr.desktop"
install -m 0644 packaging/linux/calibr-mime.xml "${root}/usr/share/mime/packages/calibr-mime.xml"
install -m 0644 packaging/icons/calibr.svg "${root}/usr/share/icons/hicolor/scalable/apps/calibr.svg"
install -m 0644 LICENSE "${root}/usr/share/doc/calibr/LICENSE"
install -m 0644 crates/calibr-app/assets/fonts/ORLO-OFL.txt "${root}/usr/share/doc/calibr/ORLO-OFL.txt"
install -m 0644 crates/calibr-app/assets/fonts/JETBRAINSMONO-OFL.txt "${root}/usr/share/doc/calibr/JETBRAINSMONO-OFL.txt"

cat >"${root}/DEBIAN/control" <<EOF
Package: calibr
Version: ${VERSION}
Section: graphics
Priority: optional
Architecture: amd64
Maintainer: ml-rust <https://github.com/ml-rust/calibr>
Homepage: https://github.com/ml-rust/calibr
Depends: libc6, libfontconfig1, libxkbcommon0
Recommends: libvulkan1, mesa-vulkan-drivers
Description: Pure-Rust parametric 3D CAD, assembly, drawing, and FEA studio
 Calibr Studio (calibr-app) and headless CLI (calibr) built on cadr, femr,
 solvr, and numr with WGPU hardware acceleration.
EOF

for hook in postinst postrm; do
  cat >"${root}/DEBIAN/${hook}" <<'EOF'
#!/bin/sh
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
if command -v update-mime-database >/dev/null 2>&1; then
  update-mime-database /usr/share/mime || true
fi
EOF
  chmod 0755 "${root}/DEBIAN/${hook}"
done

dpkg-deb --root-owner-group --build "$root" "dist/calibr-${VERSION}-linux-x86_64.deb"
