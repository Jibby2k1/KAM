#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
prior="${KAM_TOP_FOUR_REFERENCE:-/private/tmp/kam-dec01/top_four_oracle_x86_cpu/stage}"
compiler="${CXX:-c++}"
if [[ $(uname -s) == Darwin ]]; then extension=(-dynamiclib); else extension=(-shared); fi
"$compiler" -O3 -std=c++17 -fPIC -pthread -fno-fast-math -Wall -Wextra -Werror "${extension[@]}" \
  "$root/parallel_selector.cpp" "$prior/source/scripts/kam_guarded_top_four.cpp" -o "$root/selector.so"
"$compiler" --version | head -n 1 > "$root/compiler.txt"
