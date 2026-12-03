#!/bin/sh
set -eu
cd "$(dirname "$0")"
e662_py=${1:?Python 3.11 and NumPy required}
e662_cc=${2:-c++}
if command -v sha256sum >/dev/null 2>&1; then
  e662_sha=sha256sum
else
  e662_sha='shasum -a 256'
fi
$e662_sha -c E662_SOURCE.sha256
$e662_sha -c E662_PREREG.sha256
$e662_sha -c E662_GENERATED_LOCK.sha256
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-e662.XXXXXX")
trap 'rm -f "$scratch/lib.so" "$scratch/scalar" "$scratch/census" "$scratch/timing"; rmdir "$scratch"' EXIT
case "$(uname -s)" in
  Darwin)
    if [ -n "${E662_MAC_SDK:-}" ]; then
      set -- -isysroot "$E662_MAC_SDK" -dynamiclib
    else
      set -- -dynamiclib
    fi
    ;;
  *) set -- -shared ;;
esac
"$e662_cc" -std=c++17 -O3 -Wall -Wextra -Werror -fPIC "$@" cubature_e662.cc -o "$scratch/lib.so"
"$e662_py" -B fixture_e662.py --library "$scratch/lib.so" > "$scratch/scalar"
cmp generated-small.safe.json "$scratch/scalar"
"$e662_py" -B fixture_e662.py --library "$scratch/lib.so" --full-timing "$scratch/timing" > "$scratch/census"
cmp generated-census-e662.safe.json "$scratch/census"
printf '%s\n' 'Reproduced both exact E662 stencils, full B8 support counts and radius gates.'
