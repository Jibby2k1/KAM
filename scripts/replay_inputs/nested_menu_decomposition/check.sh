#!/bin/sh
set -eu

mathlib=$(CDPATH= cd -- "${1:?built Mathlib checkout required}" && pwd)
lean=${2:?absolute Lean 4.23.0 executable required}
python=${3:-python3.11}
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
    with tempfile.TemporaryDirectory(prefix='e698-mathlib-index-') as temporary:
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

if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c E698_SOURCE.sha256
else
    shasum -a 256 -c E698_SOURCE.sha256
fi

umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-antipodal-e698.XXXXXX")
trap 'rm -f "$scratch/ChordGroupDecomposition.olean" "$scratch/NestedMenuDecomposition.olean" "$scratch/audit" "$scratch/generated"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dep in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    export LEAN_PATH="$LEAN_PATH:$dep"
done
"$lean" -DwarningAsError=true -o "$scratch/ChordGroupDecomposition.olean" inherited/ChordGroupDecomposition.lean
"$lean" -DwarningAsError=true -o "$scratch/NestedMenuDecomposition.olean" NestedMenuDecomposition.lean
"$lean" -DwarningAsError=true AuditNestedMenuDecomposition.lean > "$scratch/audit"
cmp "$scratch/audit" lean-audit.txt

"$python" -B - "$scratch/audit" <<'PY'
from hashlib import sha256
from pathlib import Path
import re
import sys

inherited = Path('inherited/ChordGroupDecomposition.lean')
assert sha256(inherited.read_bytes()).hexdigest() == 'b3c4555c746ab3b413affeab8c543ffbe4edc45f966467a6f95231f76808268b'
source = Path('NestedMenuDecomposition.lean').read_text()
assert not re.search(r'\b(sorry|admit|axiom|native_decide)\b', source)
theorems = re.findall(r'^theorem (\w+)', source, re.M)
audit = Path(sys.argv[1]).read_text().strip()
rows = list(re.finditer(r"'KAM\.NestedMenuDecomposition\.(\w+)' depends on axioms: \[([^\]]+)\]", audit))
assert len(theorems) == len(set(theorems)) == len(rows) == 15
assert [row.group(1) for row in rows] == theorems
assert '\n'.join(row.group() for row in rows) == audit
standard = {'propext','Classical.choice','Quot.sound'}
assert all(set(re.split(r',\s*',row.group(2))) <= standard for row in rows)
print('Verified 15 public Lean theorems with only standard axioms.')
PY

"$python" -B fixture_e698.py > "$scratch/generated"
cmp "$scratch/generated" generated.safe.json
printf '%s\n' 'Reproduced 512 exact rational cube-pair identities and counterexamples.'
