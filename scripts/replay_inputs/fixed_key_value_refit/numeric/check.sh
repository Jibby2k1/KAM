#!/bin/sh
set -eu
cd "$(dirname "$0")"
shasum -a 256 -c E704_NUMERIC.sha256
[ "$#" -ge 1 ] || { echo "Usage: sh check.sh /absolute/python3.11 [/absolute/project_e697.py]" >&2; exit 2; }
py=$1
shift
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if [ "$#" -eq 1 ]; then
    tmp=$(mktemp)
    trap 'rm -f "$tmp"' EXIT HUP INT TERM
    "$py" -B fixture_e704.py --verified-e697-source "$1" > "$tmp"
    cmp generated.safe.json "$tmp"
elif [ "$#" -eq 0 ]; then
    "$py" -B fixture_e704.py
else
    exit 2
fi
