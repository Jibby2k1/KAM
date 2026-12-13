#!/bin/sh
set -eu
cd "$(dirname "$0")"
lean --version | grep -F 'version 4.23.0,'
cache=$(mktemp -d "$PWD/.proof.XXXXXX")
trap 'rm -f "$cache"/*.olean* "$cache"/*.ir "$cache"/*.log; rmdir "$cache"' EXIT
export LEAN_PATH="$cache:${LEAN_PATH:-}"
check() {
    src=$1
    unit=$2
    n=$3
    shasum -a 256 "$src/$unit.lean"
    lean -DwarningAsError=true -R "$src" -o "$cache/$unit.olean" "$src/$unit.lean" > "$cache/$unit.log" || { cat "$cache/$unit.log";exit 1; }
    cat "$cache/$unit.log"
    test "$(wc -l < "$cache/$unit.log")" -eq "$n"
    test "$(grep -cF 'depends on axioms: [propext, Classical.choice, Quot.sound]' "$cache/$unit.log")" -eq "$n"
}
check ../radial-replication/ranking/proof Rank 11
check ../radial-replication/city-transfer/proof Slack 11
check ../radial-replication/gate-rank/proof Reversal 20
check . Manuals 8
