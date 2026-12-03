#!/bin/sh
set -eu

mathlib=$(CDPATH= cd -- "${1:?built Mathlib checkout required}" && pwd)
lean=${2:?absolute Lean 4.23.0 executable required}
antipodal=${3:?absolute path to pinned E688 AntipodalFit.lean required}
python=${4:-python3.11}
cd "$(dirname "$0")"
case "$("$lean" --version)" in 'Lean (version 4.23.0,'*'commit 50aaf682e9b74ab92880292a25c68baa1cc81c87,'*) ;; *) exit 2 ;; esac

"$python" -B - "$mathlib" <<'PY'
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

assert sys.version_info >= (3, 11)
mathlib = Path(sys.argv[1])
expected = '37df177aaa770670452312393d4e84aaad56e7b6'
environment = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
environment.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null', GIT_OPTIONAL_LOCKS='0')
head = subprocess.run(['git', '-C', str(mathlib), 'rev-parse', 'HEAD'],
                      env=environment, capture_output=True, check=False)
if head.returncode == 0:
    assert head.stdout.decode().strip() == expected
else:
    # Cache snapshots can preserve a pinned index and object pack without an active ref.
    metadata = mathlib / '.git'
    assert not (metadata / 'HEAD').exists()
    latest_checkout = (metadata / 'logs' / 'HEAD').read_text().splitlines()[-1].split()[1]
    assert latest_checkout == expected
    with tempfile.TemporaryDirectory(prefix='e700-mathlib-index-') as temporary:
        scratch = Path(temporary)
        subprocess.run(['git', 'init', '--bare', '--quiet', '--template=', temporary],
                       env=environment, check=True)
        (scratch / 'objects' / 'info' / 'alternates').write_text(str(metadata / 'objects') + '\n')
        shutil.copyfile(metadata / 'index', scratch / 'index')
        command = ['git', '--git-dir', temporary]
        indexed = subprocess.check_output([*command, 'write-tree'], env=environment)
        pinned = subprocess.check_output([*command, 'rev-parse', expected + '^{tree}'], env=environment)
        assert indexed == pinned
PY


hash_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1"
    else
        shasum -a 256 "$1"
    fi
}

if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c E700_FORMAL.sha256
else
    shasum -a 256 -c E700_FORMAL.sha256
fi

umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-fixed-key-e700.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
cp "$antipodal" "$scratch/AntipodalFit.lean"
test "$(hash_file "$scratch/AntipodalFit.lean" | cut -d ' ' -f 1)" = \
    451bac06c4872314705d0df62310f99dca364e6b0589c8f934c33731b833b0ea
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dep in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    export LEAN_PATH="$LEAN_PATH:$dep"
done
(cd "$scratch" && "$lean" -DwarningAsError=true -o AntipodalFit.olean AntipodalFit.lean)
"$lean" -DwarningAsError=true -o "$scratch/FixedKeyReach.olean" FixedKeyReach.lean
"$lean" -DwarningAsError=true AuditFixedKeyReach.lean > "$scratch/audit"
cmp "$scratch/audit" lean-audit.txt

"$python" -B - "$scratch/audit" <<'PY_AUDIT'
from pathlib import Path
import re
import sys

source = Path('FixedKeyReach.lean').read_text()
assert not re.search(r'\b(sorry|admit|axiom|native_decide)\b', source)
names = re.findall(r'^theorem (\w+)', source, re.M)
lines = Path(sys.argv[1]).read_text().splitlines()
pattern = re.compile(r"'KAM\.FixedKeyReach\.(\w+)' depends on axioms: \[([^\]]+)\]")
matches = [pattern.fullmatch(line) for line in lines]
assert len(names) == len(set(names)) == len(matches) == 12
assert all(matches)
assert [match[1] for match in matches] == names
standard = {'propext', 'Classical.choice', 'Quot.sound'}
assert all(set(match[2].split(', ')) <= standard for match in matches)
print('Verified 12 Lean theorems with only standard axioms.')
PY_AUDIT
