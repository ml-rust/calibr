#!/usr/bin/env bash
# Write detached ASCII-armored GPG signatures (<file>.asc) for Linux packages
# and export the public key as dist/calibr-linux-signing-key.asc.
#
# Usage: sign_linux_gpg.sh FILE...
# Env: LINUX_GPG_PRIVATE_KEY (armored secret key), LINUX_GPG_PASSPHRASE.
# The key lives in a throwaway GNUPGHOME that is deleted on exit.
set -euo pipefail

: "${LINUX_GPG_PRIVATE_KEY:?LINUX_GPG_PRIVATE_KEY is required}"
: "${LINUX_GPG_PASSPHRASE:?LINUX_GPG_PASSPHRASE is required}"

if [ "$#" -eq 0 ]; then
  echo "usage: $0 FILE..." >&2
  exit 2
fi

GNUPGHOME="$(mktemp -d)"
export GNUPGHOME
chmod 0700 "$GNUPGHOME"
cleanup() {
  gpgconf --kill all >/dev/null 2>&1 || true
  rm -rf "$GNUPGHOME"
}
trap cleanup EXIT

printf '%s\n' "$LINUX_GPG_PRIVATE_KEY" | gpg --batch --quiet --import
fingerprint="$(gpg --batch --with-colons --list-secret-keys | awk -F: '/^fpr:/ { print $10; exit }')"
if [ -z "$fingerprint" ]; then
  echo "No secret key found in LINUX_GPG_PRIVATE_KEY" >&2
  exit 1
fi

for file in "$@"; do
  printf '%s' "$LINUX_GPG_PASSPHRASE" | gpg --batch --yes --quiet \
    --pinentry-mode loopback --passphrase-fd 0 \
    --local-user "$fingerprint" \
    --armor --detach-sign --output "${file}.asc" "$file"
  gpg --batch --verify "${file}.asc" "$file"
done

key_out="$(dirname "$1")/calibr-linux-signing-key.asc"
gpg --batch --armor --export "$fingerprint" >"$key_out"

echo "Signed with key ${fingerprint}"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  echo "Linux packages signed with GPG key \`${fingerprint}\`." >>"$GITHUB_STEP_SUMMARY"
fi
