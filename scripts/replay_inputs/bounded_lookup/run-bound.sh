#!/usr/bin/env bash
set -euo pipefail
stage="${1:?}"
jobdir="${2:?}"
{
    uname -sm
    awk -F ': ' '/model name/ {print $2; exit}' /proc/cpuinfo
    taskset -pc "$$"
    python --version
} > "$jobdir/runtime.txt"
python -B "$stage/short/locator_probe.py" "$jobdir/short.json"
python -B "$stage/padded/locator_probe.py" "$jobdir/padded.json"
cd "$jobdir"
sha256sum padded.json short.json runtime.txt > received.sha256
