#!/bin/sh
set -eu
cd "$(dirname "$0")"
e659_py=${1:?Python 3.11 and NumPy required}
e659_cc=${2:-c++}
if command -v sha256sum >/dev/null 2>&1; then
  e659_sha=sha256sum
else
  e659_sha='shasum -a 256'
fi
$e659_sha -c E659_SOURCE.sha256
$e659_sha -c E659_PREREG.sha256
$e659_sha -c E659_GENERATED_LOCK.sha256
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-e659.XXXXXX")
trap 'rm -f "$scratch/lib.so" "$scratch/scalar" "$scratch/census" "$scratch/timing" "$scratch/radius"; rmdir "$scratch"' EXIT
case "$(uname -s)" in
  Darwin)
    if [ -n "${E659_MAC_SDK:-}" ]; then
      set -- -isysroot "$E659_MAC_SDK" -dynamiclib
    else
      set -- -dynamiclib
    fi
    ;;
  *) set -- -shared ;;
esac
"$e659_cc" -std=c++17 -O3 -Wall -Wextra -Werror -fPIC "$@" renderer_e659.cc -o "$scratch/lib.so"
"$e659_py" -B fixture_e659.py --library "$scratch/lib.so" > "$scratch/scalar"
cmp generated-small.safe.json "$scratch/scalar"
"$e659_py" -B fixture_e659.py --library "$scratch/lib.so" --full-timing "$scratch/timing" > "$scratch/census"
cmp generated-census.safe.json "$scratch/census"
"$e659_py" -B explain_radius_e659.py --library "$scratch/lib.so" > "$scratch/radius"
cmp generated-radius-explanation.safe.json "$scratch/radius"
printf '%s\n' 'Reproduced the exact E659 small and complete generated censuses and the radius explanation.'
