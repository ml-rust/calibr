#!/usr/bin/env bash
# Verify a Developer ID signed, notarized, stapled Calibr DMG on macOS.
#
# Usage: verify_signatures.sh <calibr.dmg> [<calibr.tar.gz>]
# Env:   APPLE_TEAM_ID (optional) - expected TeamIdentifier.
#
# Checks: DMG signature, Gatekeeper and stapled ticket; Calibr.app strict
# signature, Developer ID authority, hardened runtime, team; Gatekeeper on
# the app; nested binaries; `calibr --version`. With a tarball, also checks
# the loose binaries carry the same Developer ID signature.
set -euo pipefail

dmg="${1:?usage: verify_signatures.sh <dmg> [<tar.gz>]}"
archive="${2:-}"

work="$(mktemp -d)"
mount_point="${work}/mnt"
mkdir -p "$mount_point"
cleanup() {
  hdiutil detach "$mount_point" -quiet >/dev/null 2>&1 || true
  rm -rf "$work"
}
trap cleanup EXIT

fail() {
  echo "::error title=Signature verification failed::$*"
  exit 1
}

check_identity() {
  local target="$1" details
  details="$(codesign -dvv "$target" 2>&1)"
  grep -q '^Authority=Developer ID Application:' <<<"$details" ||
    fail "${target##*/}: not signed with a Developer ID Application certificate"
  grep -q '^Timestamp=' <<<"$details" ||
    fail "${target##*/}: no secure timestamp"
  if [ -n "${APPLE_TEAM_ID:-}" ]; then
    grep -q "^TeamIdentifier=${APPLE_TEAM_ID}\$" <<<"$details" ||
      fail "${target##*/}: unexpected TeamIdentifier"
  fi
}

check_runtime() {
  local target="$1"
  codesign -dvv "$target" 2>&1 | grep -Eq '^CodeDirectory .*flags=.*\(runtime\)' ||
    fail "${target##*/}: hardened runtime not enabled"
}

echo "== DMG: ${dmg}"
codesign --verify --strict --verbose=2 "$dmg"
check_identity "$dmg"
spctl --assess --type open --context context:primary-signature --verbose=2 "$dmg"
xcrun stapler validate "$dmg"

hdiutil attach "$dmg" -nobrowse -readonly -mountpoint "$mount_point" -quiet
app="${mount_point}/Calibr.app"
[ -d "$app" ] || fail "Calibr.app not found in ${dmg##*/}"

echo "== App: ${app}"
codesign --verify --strict --deep --verbose=2 "$app"
for target in "$app" "${app}/Contents/MacOS/calibr-app" "${app}/Contents/MacOS/calibr"; do
  check_identity "$target"
  check_runtime "$target"
done
spctl --assess --type execute --verbose=2 "$app"

cli="${app}/Contents/MacOS/calibr"
if [ "$(lipo -archs "$cli")" = "$(uname -m)" ] || arch -x86_64 /usr/bin/true >/dev/null 2>&1; then
  "$cli" --version
else
  echo "::warning::Skipping calibr --version: no Rosetta for $(lipo -archs "$cli") on $(uname -m)"
fi

if [ -n "$archive" ]; then
  echo "== Tarball: ${archive}"
  mkdir -p "${work}/tar"
  tar -xzf "$archive" -C "${work}/tar"
  for bin in calibr calibr-app; do
    codesign --verify --strict --verbose=2 "${work}/tar/${bin}"
    check_identity "${work}/tar/${bin}"
    check_runtime "${work}/tar/${bin}"
  done
fi

echo "All macOS signature checks passed."
