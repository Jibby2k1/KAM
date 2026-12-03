#!/bin/sh
set -eu
cd "$(dirname "$0")"
e663_py=${1:?Python 3.11 and NumPy required}
e663_cc=${2:-c++}
if command -v sha256sum >/dev/null 2>&1; then
  e663_sha=sha256sum
else
  e663_sha='shasum -a 256'
fi
$e663_sha -c E663_PHYSICAL.sha256
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-e663.XXXXXX")
trap 'rm -f "$scratch/lib.so" "$scratch/scalar" "$scratch/plan" "$scratch/timing"; rmdir "$scratch"' EXIT
case "$(uname -s)" in
  Darwin)
    if [ -n "${E663_MAC_SDK:-}" ]; then
      set -- -isysroot "$E663_MAC_SDK" -dynamiclib
    else
      set -- -dynamiclib
    fi
    ;;
  *) set -- -shared ;;
esac
"$e663_cc" -std=c++17 -O3 -Wall -Wextra -Werror -fPIC "$@" states_e663.cc -o "$scratch/lib.so"
"$e663_py" -B fixture_physical_e663.py --library "$scratch/lib.so" > "$scratch/scalar"
cmp physical-generated.safe.json "$scratch/scalar"
"$e663_py" -B profile_e663.py --library "$scratch/lib.so" --timing "$scratch/timing" > "$scratch/plan"
cmp physical-plan-generated.safe.json "$scratch/plan"
printf '%s\n' 'Reproduced the E663 complete generated physical planner and hook fixtures.'
