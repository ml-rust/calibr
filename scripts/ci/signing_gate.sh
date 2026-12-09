#!/usr/bin/env bash
# Decide whether a release platform can be signed.
#
# Usage: signing_gate.sh <platform> SPEC...
#
# Each SPEC names environment variables that must be non-empty:
#   NAME              one required variable
#   A+B|C+D           alternatives: satisfied when every variable of one
#                     alternative is set; a partially set alternative counts
#                     as missing, so half-finished configuration never signs
#
# Writes `sign=true|false` to $GITHUB_OUTPUT. When anything is missing and
# REQUIRE_SIGNING=true, prints an ::error:: with the missing NAMES and exits 1;
# otherwise prints a ::warning:: and notes the skip in $GITHUB_STEP_SUMMARY.
# Only variable names are ever printed, never values.
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <platform> SPEC..." >&2
  exit 2
fi

platform="$1"
shift

is_set() {
  [ -n "${!1:-}" ]
}

missing=()

check_alternatives() {
  local spec="$1" alt name set_count satisfied=false
  local -a alts=() names=() partial=()
  IFS='|' read -r -a alts <<<"$spec"
  for alt in "${alts[@]}"; do
    IFS='+' read -r -a names <<<"$alt"
    set_count=0
    for name in "${names[@]}"; do
      if is_set "$name"; then
        set_count=$((set_count + 1))
      fi
    done
    if [ "$set_count" -eq "${#names[@]}" ]; then
      satisfied=true
    elif [ "$set_count" -gt 0 ]; then
      for name in "${names[@]}"; do
        is_set "$name" || partial+=("$name")
      done
    fi
  done

  if [ "${#partial[@]}" -gt 0 ]; then
    missing+=("${partial[@]}")
  elif [ "$satisfied" != true ]; then
    missing+=("one of (${spec//|/ or })")
  fi
}

for spec in "$@"; do
  if [[ "$spec" == *"|"* || "$spec" == *"+"* ]]; then
    check_alternatives "$spec"
  elif ! is_set "$spec"; then
    missing+=("$spec")
  fi
done

output="${GITHUB_OUTPUT:-/dev/null}"
summary="${GITHUB_STEP_SUMMARY:-/dev/null}"

if [ "${#missing[@]}" -eq 0 ]; then
  echo "sign=true" >>"$output"
  echo "Signing enabled for ${platform}."
  exit 0
fi

list="$(printf '%s, ' "${missing[@]}")"
list="${list%, }"

if [ "${REQUIRE_SIGNING:-false}" = "true" ]; then
  echo "::error title=Signing required::${platform}: missing signing configuration: ${list}"
  exit 1
fi

echo "sign=false" >>"$output"
echo "::warning title=Signing skipped::${platform}: missing ${list}. Artifacts for this platform are published unsigned."
{
  echo "### Signing skipped: ${platform}"
  echo
  echo "Missing configuration: ${list}."
  echo "Artifacts for ${platform} are not signed."
  echo
} >>"$summary"
