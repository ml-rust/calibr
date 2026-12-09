#!/usr/bin/env bash
# Generate packaging/flatpak/cargo-sources.json from Cargo.lock so the
# Flatpak build can vendor every crate offline.
#
# Runs inside the flatpak-github-actions container. The generator is fetched
# from flatpak-builder-tools at a pinned commit.
set -euo pipefail

GENERATOR_COMMIT="41c20aa10819cdb2a4f3ca171758a96d1955c018"
GENERATOR_URL="https://raw.githubusercontent.com/flatpak/flatpak-builder-tools/${GENERATOR_COMMIT}/cargo/flatpak-cargo-generator.py"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

[ -f Cargo.lock ] || {
  echo "Cargo.lock missing: download the prepare-inputs artifact first" >&2
  exit 1
}

# The generator needs aiohttp and tomlkit.
if ! python3 -c 'import aiohttp, tomlkit' >/dev/null 2>&1; then
  if command -v dnf >/dev/null 2>&1; then
    dnf install -y --setopt=install_weak_deps=False python3-aiohttp python3-tomlkit
  else
    python3 -m pip install --user aiohttp tomlkit
  fi
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

curl --proto '=https' --tlsv1.2 -fsSL --retry 3 -o "${work}/flatpak-cargo-generator.py" "$GENERATOR_URL"
python3 -I "${work}/flatpak-cargo-generator.py" Cargo.lock -o packaging/flatpak/cargo-sources.json
echo "Wrote packaging/flatpak/cargo-sources.json"
