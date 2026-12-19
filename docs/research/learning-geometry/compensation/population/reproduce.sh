#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
bin="${PYTHON:-python3}"
out=$(mktemp -d)
trap 'rm -f "$out"/{checks,targets,decisions,fixed,hidden,visible}.csv; rmdir "$out"' EXIT
shasum -a 256 -sc LOCK.sha
"$bin" -Bu learn.py "$out"
"$bin" -Bu audit.py "$out"
for name in targets checks decisions fixed hidden visible; do cmp "$out/$name.csv" "$name.csv"; done
echo 'All six tables replayed byte for byte'
