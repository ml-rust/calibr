#!/usr/bin/env bash
# Fail when a tracked Rust source file under crates/*/src exceeds the line limit.
#
#   scripts/ci/check_file_sizes.sh
#
# Rule: the raw `wc -l` line count (blanks and comments included) of every file
# matched by `git ls-files 'crates/*/src/**/*.rs'` must be at most 3000.
# Files listed in scripts/ci/file_size_allowlist.txt as `<path> <ceiling>` (one
# per line, `#` comments and blank lines ignored) may exceed the limit but never
# grow past their ceiling. Lower or remove an entry when its file is split; an
# entry whose file no longer exists is reported as stale and fails the check.

set -euo pipefail

MAX_LINES=3000
ALLOWLIST="scripts/ci/file_size_allowlist.txt"

declare -A allowed=()
if [[ -f "$ALLOWLIST" ]]; then
    while IFS= read -r entry || [[ -n "$entry" ]]; do
        entry="${entry%%#*}"
        entry="${entry#"${entry%%[![:space:]]*}"}"
        entry="${entry%"${entry##*[![:space:]]}"}"
        if [[ -n "$entry" ]]; then
            # The ceiling is the last field, so the path itself may contain spaces.
            ceiling="${entry##*[[:space:]]}"
            path="${entry%[[:space:]]*}"
            path="${path%"${path##*[![:space:]]}"}"
            allowed["$path"]="$ceiling"
        fi
    done < "$ALLOWLIST"
fi

offenders=0
declare -A seen=()
while IFS= read -r -d '' file; do
    seen["$file"]=1
    limit="${allowed[$file]:-$MAX_LINES}"
    lines=$(wc -l < "$file")
    if (( lines > limit )); then
        echo "$file: $lines lines (max $limit)"
        offenders=$((offenders + 1))
    fi
done < <(git ls-files -z ':(glob)crates/*/src/**/*.rs')

for path in "${!allowed[@]}"; do
    if [[ -z "${seen[$path]:-}" ]]; then
        echo "$ALLOWLIST: stale entry '$path' (file no longer exists); remove it"
        offenders=$((offenders + 1))
    fi
done

if (( offenders > 0 )); then
    echo "::error::$offenders problem(s): files over their line limit or stale allowlist entries. Split files into modules and prune the allowlist."
    exit 1
fi
