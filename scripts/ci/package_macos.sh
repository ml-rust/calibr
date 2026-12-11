#!/usr/bin/env bash
# Package Calibr for macOS: Calibr.app, .tar.gz, and .dmg in dist/.
#
# Env:
#   TARGET, VERSION, TAG, ARTIFACT_SUFFIX   build coordinates
#   SIGN=true|false                         from scripts/ci/signing_gate.sh
# When SIGN=true:
#   APPLE_CERTIFICATE_B64, APPLE_CERTIFICATE_PASSWORD, APPLE_TEAM_ID
#   and either APPLE_API_KEY_B64 + APPLE_API_KEY_ID + APPLE_API_ISSUER
#   (App Store Connect API key, preferred) or APPLE_ID + APPLE_APP_PASSWORD.
#
# Signed flow: sign Mach-O binaries inside-out with the hardened runtime,
# build the DMG, sign it, notarize it, staple the ticket. The tarball carries
# the same signed binaries, so Gatekeeper finds their notarization online.
# Unsigned flow: ad-hoc signatures only, and artifacts get "-unsigned" in
# their file names.
set -euo pipefail

: "${TARGET:?TARGET is required}"
: "${VERSION:?VERSION is required}"
: "${TAG:?TAG is required}"
: "${ARTIFACT_SUFFIX:?ARTIFACT_SUFFIX is required}"
SIGN="${SIGN:-false}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

bin_dir="target/${TARGET}/release"
icns="packaging/icons/calibr.icns"
entitlements="packaging/macos/entitlements.plist"
bundle_id="org.ml-rust.calibr"

unsigned_suffix=""
if [ "$SIGN" != "true" ]; then
  unsigned_suffix="-unsigned"
fi
archive="dist/calibr-${TAG}-${ARTIFACT_SUFFIX}${unsigned_suffix}.tar.gz"
dmg="dist/calibr-${VERSION}-${TARGET}${unsigned_suffix}.dmg"

work="$(mktemp -d)"
keychain="${work}/calibr-signing.keychain-db"
cleanup() {
  if [ -f "$keychain" ]; then
    security delete-keychain "$keychain" >/dev/null 2>&1 || true
  fi
  rm -rf "$work"
}
trap cleanup EXIT

[ -f "$icns" ] || {
  echo "${icns} missing: run scripts/ci/make_icons.sh icns first" >&2
  exit 1
}

# ---------------------------------------------------------------- app bundle
dmg_root="${work}/dmg_root"
app="${dmg_root}/Calibr.app"
mkdir -p "${app}/Contents/MacOS" "${app}/Contents/Resources" dist
install -m 0755 "${bin_dir}/calibr-app" "${app}/Contents/MacOS/calibr-app"
install -m 0755 "${bin_dir}/calibr" "${app}/Contents/MacOS/calibr"
install -m 0644 "$icns" "${app}/Contents/Resources/calibr.icns"
install -m 0644 crates/calibr-app/assets/fonts/ORLO-OFL.txt "${app}/Contents/Resources/ORLO-OFL.txt"
install -m 0644 crates/calibr-app/assets/fonts/JETBRAINSMONO-OFL.txt "${app}/Contents/Resources/JETBRAINSMONO-OFL.txt"
sed "s/@VERSION@/${VERSION}/g" packaging/macos/Info.plist.in >"${app}/Contents/Info.plist"
plutil -lint "${app}/Contents/Info.plist"

# ------------------------------------------------------------------- signing
identity=""
setup_keychain() {
  local cert="${work}/developer-id.p12" pass
  pass="$(uuidgen)"
  printf '%s' "$APPLE_CERTIFICATE_B64" | base64 --decode >"$cert"
  security create-keychain -p "$pass" "$keychain"
  security set-keychain-settings -lut 21600 "$keychain"
  security unlock-keychain -p "$pass" "$keychain"
  security import "$cert" -P "$APPLE_CERTIFICATE_PASSWORD" -A -t cert -f pkcs12 -k "$keychain" >/dev/null
  rm -f "$cert"
  security set-key-partition-list -S apple-tool:,apple: -k "$pass" "$keychain" >/dev/null
  # Keep the existing search list so system roots and intermediates resolve.
  local existing=()
  while IFS= read -r line; do
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%\"}"
    existing+=("${line#\"}")
  done < <(security list-keychains -d user)
  security list-keychains -d user -s "$keychain" "${existing[@]}"

  identity="$(security find-identity -v -p codesigning "$keychain" |
    awk -F'"' '/Developer ID Application/ { print $2; exit }')"
  if [ -z "$identity" ]; then
    echo "No Developer ID Application identity in APPLE_CERTIFICATE_B64" >&2
    exit 1
  fi
  case "$identity" in
    *"(${APPLE_TEAM_ID})"*) ;;
    *)
      echo "Signing identity does not belong to APPLE_TEAM_ID" >&2
      exit 1
      ;;
  esac
}

sign() {
  # No --deep: every nested binary is signed explicitly, inside-out.
  codesign --force --options runtime --timestamp \
    --entitlements "$entitlements" \
    --keychain "$keychain" \
    --sign "$identity" "$@"
}

notary_auth=()
setup_notary_auth() {
  if [ -n "${APPLE_API_KEY_B64:-}" ]; then
    local key="${work}/AuthKey_${APPLE_API_KEY_ID}.p8"
    printf '%s' "$APPLE_API_KEY_B64" | base64 --decode >"$key"
    notary_auth=(--key "$key" --key-id "$APPLE_API_KEY_ID" --issuer "$APPLE_API_ISSUER")
  else
    notary_auth=(--apple-id "$APPLE_ID" --password "$APPLE_APP_PASSWORD" --team-id "$APPLE_TEAM_ID")
  fi
}

notarize() {
  local file="$1" result="${work}/notary-submit.json" status id
  xcrun notarytool submit "$file" "${notary_auth[@]}" \
    --wait --timeout 30m --output-format json >"$result" || true
  status="$(plutil -extract status raw -o - "$result" 2>/dev/null || echo unknown)"
  id="$(plutil -extract id raw -o - "$result" 2>/dev/null || echo "")"
  echo "Notarization ${id:-<no id>}: ${status}"
  if [ "$status" != "Accepted" ]; then
    if [ -n "$id" ]; then
      xcrun notarytool log "$id" "${notary_auth[@]}" || true
    fi
    echo "::error title=Notarization failed::${file##*/}: status ${status}"
    exit 1
  fi
}

if [ "$SIGN" = "true" ]; then
  setup_keychain
  setup_notary_auth
  sign --identifier "${bundle_id}.cli" "${app}/Contents/MacOS/calibr"
  sign --identifier "$bundle_id" "${app}/Contents/MacOS/calibr-app"
  sign "$app"
  codesign --verify --strict --verbose=2 "$app"
else
  # No Developer ID: ad-hoc sign inside-out so the bundle seal is consistent
  # and the binaries run on Apple Silicon. Gatekeeper still treats it as
  # unidentified, hence the -unsigned file names.
  codesign --force --sign - --identifier "${bundle_id}.cli" "${app}/Contents/MacOS/calibr"
  codesign --force --sign - --identifier "$bundle_id" "${app}/Contents/MacOS/calibr-app"
  codesign --force --sign - "$app"
  codesign --verify --strict --verbose=2 "$app"
fi

# ------------------------------------------------------------------- tarball
# Same file names and layout as before; binaries are the (signed) bundle copies.
staging="${work}/staging"
mkdir -p "$staging"
cp -p "${app}/Contents/MacOS/calibr" "${app}/Contents/MacOS/calibr-app" "$staging/"
cp LICENSE README.md crates/calibr-app/assets/fonts/ORLO-OFL.txt crates/calibr-app/assets/fonts/JETBRAINSMONO-OFL.txt "$staging/"
tar -czf "$archive" -C "$staging" calibr calibr-app LICENSE README.md ORLO-OFL.txt JETBRAINSMONO-OFL.txt

# ----------------------------------------------------------------------- dmg
ln -s /Applications "${dmg_root}/Applications"
for attempt in 1 2 3 4 5; do
  if hdiutil create -volname Calibr -srcfolder "$dmg_root" -ov -format UDZO "$dmg"; then
    break
  fi
  if [ "$attempt" -eq 5 ]; then
    exit 1
  fi
  sleep 5
done

if [ "$SIGN" = "true" ]; then
  codesign --force --timestamp --keychain "$keychain" --sign "$identity" "$dmg"
  notarize "$dmg"
  xcrun stapler staple "$dmg"
  xcrun stapler validate "$dmg"
fi

echo "Packaged:"
ls -l dist
