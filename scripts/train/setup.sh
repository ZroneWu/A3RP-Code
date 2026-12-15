#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${1:-}" in
    sft)
        framework=llamafactory
        repo=https://github.com/hiyouga/LLaMA-Factory.git
        rev=c5aecaf31de46ace2a7bc243810b995957b84c0b ;;
    rl)
        framework=easyr1
        repo=https://github.com/hiyouga/EasyR1.git
        rev=4d13ebe55ad75230305e58a3e9cf48cd58042258 ;;
    *) echo 'Usage: bash scripts/train/setup.sh sft|rl' >&2; exit 2 ;;
esac
path="third_party/$framework"
if [[ ! -d "$path/.git" ]]; then
    mkdir -p third_party
    mkdir "$path"
    git -C "$path" init -q
    git -C "$path" remote add origin "$repo"
    git -C "$path" fetch --depth 1 origin "$rev"
    git -C "$path" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$path" rev-parse HEAD)" == "$rev" ]] || { echo "Unexpected revision in $path" >&2; exit 1; }
if [[ "$1" == rl ]]; then
    patch="$PWD/train/easyr1/runtime.patch"
    if ! git -C "$path" apply --check --reverse "$patch" 2>/dev/null; then
        git -C "$path" apply --check "$patch"
        git -C "$path" apply "$patch"
    fi
fi
python -m pip install --no-deps -e "$path"
