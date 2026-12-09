#!/usr/bin/env bash
set -euo pipefail

slug="${1:-impeller}"
stage_dir="${2:-}"
cleanup_stage=false

if [[ -z "$stage_dir" ]]; then
    stage_dir="$(mktemp -d)"
    cleanup_stage=true
fi

work_dir="$(mktemp -d)"
cleanup() {
    rm -rf "$work_dir"
    if [[ "$cleanup_stage" == "true" ]]; then
        rm -rf "$stage_dir"
    fi
}
trap cleanup EXIT

repo_root="$(git rev-parse --show-toplevel)"
source_sha="$(git -C "$repo_root" rev-parse HEAD)"
origin_url="$(git -C "$repo_root" remote get-url origin)"

cargo run --release -p calibr-app --bin calibr-screenshots -- \
    --bench "$slug" \
    --out-dir "$stage_dir"

shopt -s nullglob
dark_pngs=("$stage_dir"/dark/*.png)
light_pngs=("$stage_dir"/light/*.png)
shopt -u nullglob

if [[ ${#dark_pngs[@]} -eq 0 ]]; then
    echo "missing dark/*.png screenshots in $stage_dir" >&2
    exit 1
fi
if [[ ${#light_pngs[@]} -eq 0 ]]; then
    echo "missing light/*.png screenshots in $stage_dir" >&2
    exit 1
fi
for required in manifest.json benchmark-report.json benchmark-report.md; do
    if [[ ! -s "$stage_dir/$required" ]]; then
        echo "missing or empty $required in $stage_dir" >&2
        exit 1
    fi
done

old_tree=""
if git -C "$repo_root" fetch --depth 1 origin +screenshots:refs/remotes/origin/screenshots 2>/dev/null; then
    old_tree="$(git -C "$repo_root" rev-parse origin/screenshots^{tree})"
    git -C "$repo_root" archive origin/screenshots | tar -x -C "$work_dir"
fi

target_dir="$work_dir/benches/$slug"
rm -rf "$target_dir"
mkdir -p "$target_dir/dark" "$target_dir/light"

cp "${dark_pngs[@]}" "$target_dir/dark/"
cp "${light_pngs[@]}" "$target_dir/light/"
cp "$stage_dir/manifest.json" "$target_dir/manifest.json"
cp "$stage_dir/benchmark-report.json" "$target_dir/benchmark-report.json"
cp "$stage_dir/benchmark-report.md" "$target_dir/benchmark-report.md"

cd "$work_dir"
git init -b screenshots
git add -A
new_tree="$(git write-tree)"

if [[ -n "$old_tree" && "$new_tree" == "$old_tree" ]]; then
    echo "Screenshots tree unchanged (${new_tree}); skipping push."
    exit 0
fi

git commit -m "chore(bench-screenshots): publish benches/${slug} from ${source_sha:0:12}"
git remote add origin "$origin_url"
git push --force origin screenshots
