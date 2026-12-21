#!/usr/bin/env bash
# apply-patches.sh — apply third_party/patches/*.patch (in name order) to the pinned llama.cpp
# submodule. Idempotent: a patch that is already applied is skipped.
#
#   third_party/apply-patches.sh             apply what is missing
#   third_party/apply-patches.sh --status    only report applied / not applied
#   third_party/apply-patches.sh --reverse   un-apply (reverse order)
#
# The patches carry our llama.cpp changes until a fork exists (spec 규칙 4, docs/llama-pin.md).
# Regenerate one patch after editing the submodule with a diff limited to the files that patch owns:
#   git -C third_party/llama.cpp add -N <new files> && git -C third_party/llama.cpp diff -- <its files> > third_party/patches/<name>.patch
#   git -C third_party/llama.cpp reset -q -- <new files>
# (0001 owns the hook files, 0002 owns src/models/gemma4.cpp, 0003 owns src/llama-memory-hybrid-idx.cpp and src/llama-context.cpp,
# 0004 owns src/models/qwen4exp.cpp, 0005 owns src/llama-context.h and adds a hunk to src/llama-context.cpp after 0003's: reverse the
# later patches before you regenerate an earlier one that shares a file).
# A patch on a file that an earlier patch owns (0005): stage the earlier state and diff the work tree against the index, so the diff holds
# only its own hunks:
#   git -C third_party/llama.cpp apply --reverse ../patches/0005-*.patch && git -C third_party/llama.cpp add src/llama-context.cpp
#   (edit, or apply the patch again), then
#   git -C third_party/llama.cpp diff -- src/llama-context.h src/llama-context.cpp > third_party/patches/0005-dflash-layer-input-buffer.patch
#   git -C third_party/llama.cpp reset -q
set -euo pipefail

PIN=aa16847d7c49c1094d076dc8e1cdd2413b485a98

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo="$here/llama.cpp"
mode=apply
case "${1:-}" in
    "")         ;;
    --status)   mode=status ;;
    --reverse)  mode=reverse ;;
    -h|--help)  sed -n '2,13p' "$0"; exit 0 ;;
    *)          echo "usage: $0 [--status|--reverse]" >&2; exit 2 ;;
esac

if [ ! -e "$repo/.git" ]; then
    echo "error: $repo is not a checkout (run: git submodule update --init third_party/llama.cpp)" >&2
    exit 1
fi

head=$(git -C "$repo" rev-parse HEAD)
if [ "$head" != "$PIN" ]; then
    echo "warning: llama.cpp HEAD is $head, the patches are made for the pin $PIN (docs/llama-pin.md)" >&2
fi

shopt -s nullglob
patches=("$here"/patches/*.patch)
if [ ${#patches[@]} -eq 0 ]; then
    echo "no patches in $here/patches"
    exit 0
fi
if [ "$mode" = reverse ]; then
    reversed=()
    for (( i=${#patches[@]}-1; i>=0; i-- )); do reversed+=("${patches[$i]}"); done
    patches=("${reversed[@]}")
fi

rc=0
for p in "${patches[@]}"; do
    name=$(basename "$p")
    if git -C "$repo" apply --check "$p" 2>/dev/null; then
        state=missing
    elif git -C "$repo" apply --reverse --check "$p" 2>/dev/null; then
        state=applied
    else
        state=conflict
    fi
    case "$mode:$state" in
        apply:missing)     git -C "$repo" apply --whitespace=nowarn "$p"; echo "applied        $name" ;;
        apply:applied)     echo "already applied $name" ;;
        reverse:applied)   git -C "$repo" apply --reverse "$p"; echo "reversed       $name" ;;
        reverse:missing)   echo "not applied    $name" ;;
        status:applied)    echo "applied        $name" ;;
        status:missing)    echo "not applied    $name" ;;
        *:conflict)
            echo "error: $name neither applies cleanly nor is fully applied to $repo:" >&2
            git -C "$repo" apply --check -v "$p" >&2 || true
            rc=1
            [ "$mode" = status ] || exit 1
            ;;
    esac
done
exit $rc
