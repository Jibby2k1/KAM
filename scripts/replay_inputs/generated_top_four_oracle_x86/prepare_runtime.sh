#!/usr/bin/env bash
set -euo pipefail
stage=${1:?stage path}
output=${2:?fresh output directory}
locksha=${3:?sealed manifest SHA-256}
cd "$stage"
printf '%s  manifest.json\n' "$locksha" | sha256sum -c -
sha256sum --quiet -c sources.sha256
mkdir "$output"
/usr/bin/c++ --version > "$output/compiler.txt"
/usr/bin/c++ -O3 -std=c++17 -shared -fPIC source/scripts/kam_guarded_top_four.cpp -o "$output/select.so"
