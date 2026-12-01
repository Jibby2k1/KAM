#!/usr/bin/env bash
set -euo pipefail

mathlib_dir=${1:?Usage: check_kam_lean.sh PINNED_MATHLIB_CHECKOUT}
repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
expected=37df177aaa770670452312393d4e84aaad56e7b6
[[ "$(git -C "$mathlib_dir" rev-parse HEAD)" == "$expected" ]]
jobs=${KAM_LEAN_JOBS:-1}
if [[ ! "$jobs" =~ ^[1-9][0-9]*$ ]]; then
    printf '%s\n' 'KAM_LEAN_JOBS must be a positive integer.' >&2
    exit 2
fi
verification_dir=$(mktemp -d)
trap 'rm -rf -- "$verification_dir"' EXIT
cd "$mathlib_dir"
lake env lean --version

audit_source() {
    local source=$1 name audit
    name=$(basename "$source" .lean)
    audit="$verification_dir/$name.lean"
    cp "$source" "$audit"
    printf '\n' >> "$audit"
    awk -v module="KAM.$name" '
        /^(@\[[^]]*\][[:space:]]+)*theorem[[:space:]]+/ {
            sub(/^(@\[[^]]*\][[:space:]]+)*/, "")
            print "#print axioms " module "." $2
        }
    ' "$source" >> "$audit"
    if ! lake env lean -DwarningAsError=true --root="$verification_dir" "$audit" > "$verification_dir/$name.log"; then
        cat "$verification_dir/$name.log" >&2
        exit 1
    fi
    python3 - "$source" "$verification_dir/$name.log" <<'PY'
import hashlib
from pathlib import Path
import re
import sys

source, report = map(Path, sys.argv[1:])
text = source.read_text()
names = re.findall(r"^(?:@\[[^\n\]]*\][ \t]+)*theorem[ \t]+(\w+)", text, re.M)
rows = []
for line in report.read_text().splitlines():
    if line.startswith("'KAM."):
        rows.append(line)
    else:
        assert rows and line.startswith((" ", "\t")), line
        rows[-1] += " " + line.strip()
assert len(rows) == len(names), rows
standard = {"propext", "Classical.choice", "Quot.sound"}
for name, row in zip(names, rows):
    prefix = f"'KAM.{source.stem}.{name}' "
    assert row.startswith(prefix), row
    axiom = re.fullmatch(r"depends on axioms: \[([^\]]*)\]", row[len(prefix):])
    if axiom:
        assert set(filter(None, axiom[1].split(", "))) <= standard, row
    else:
        assert row[len(prefix):] == "does not depend on any axioms", row
print(source.name, hashlib.sha256(source.read_bytes()).hexdigest())
print(*rows, sep="\n")
PY
}

sources=("$repo_dir"/docs/research/*.lean)
if [[ "$jobs" == 1 ]]; then
    for source in "${sources[@]}"; do
        audit_source "$source"
    done
else
    export verification_dir
    export -f audit_source
    printf '%s\0' "${sources[@]}" | xargs -0 -n 1 -P "$jobs" bash -c '
        set -euo pipefail
        name=$(basename "$1" .lean)
        audit_source "$1" > "$verification_dir/$name.receipt"
    ' _
    for source in "${sources[@]}"; do
        name=$(basename "$source" .lean)
        cat "$verification_dir/$name.receipt"
    done
fi
