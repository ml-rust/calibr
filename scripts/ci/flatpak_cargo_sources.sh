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

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# The generator needs aiohttp and tomlkit. Install them into a private
# directory: user site-packages and system pip installs are not reliably
# visible in the container.
pydeps="${work}/pydeps"
PIP_USER=0 python3 -m pip install --quiet --disable-pip-version-check --no-cache-dir \
  --target "$pydeps" aiohttp tomlkit
PYTHONPATH="$pydeps" python3 -s -c 'import aiohttp, tomlkit' || {
  echo "aiohttp/tomlkit not importable from $pydeps" >&2
  ls "$pydeps" >&2
  exit 1
}

curl --proto '=https' --tlsv1.2 -fsSL --retry 3 -o "${work}/flatpak-cargo-generator.py" "$GENERATOR_URL"
PYTHONPATH="$pydeps" python3 -s "${work}/flatpak-cargo-generator.py" Cargo.lock -o packaging/flatpak/cargo-sources.json
echo "Wrote packaging/flatpak/cargo-sources.json"
