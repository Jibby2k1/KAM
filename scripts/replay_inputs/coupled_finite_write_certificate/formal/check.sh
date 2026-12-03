#!/bin/sh
set -eu

mathlib=$(CDPATH= cd -- "${1:?built Mathlib checkout required}" && pwd)
lean=${2:?absolute Lean 4.23.0 executable required}
python=${3:-python3}
cd "$(dirname "$0")"
case "$("$lean" --version)" in
    'Lean (version 4.23.0,'*'commit 50aaf682e9b74ab92880292a25c68baa1cc81c87,'*) ;;
    *) exit 2 ;;
esac

"$python" -B - "$mathlib" <<'PY'
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

mathlib = Path(sys.argv[1])
expected = '37df177aaa770670452312393d4e84aaad56e7b6'
environment = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
environment.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null', GIT_OPTIONAL_LOCKS='0')
head = subprocess.run(['git', '-C', str(mathlib), 'rev-parse', 'HEAD'],
                      env=environment, capture_output=True, check=False)
if head.returncode == 0:
    assert head.stdout.decode().strip() == expected
else:
    # Built cache snapshots can preserve a pinned index with no active ref.
    metadata = mathlib / '.git'
    assert not (metadata / 'HEAD').exists()
    assert (metadata / 'logs' / 'HEAD').read_text().splitlines()[-1].split()[1] == expected
    with tempfile.TemporaryDirectory(prefix='kam-coupled-mathlib-index-') as temporary:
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
    sha256sum -c E749_FORMAL.sha256
else
    shasum -a 256 -c E749_FORMAL.sha256
fi

umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-coupled-chart.XXXXXX")
trap 'rm -f "$scratch/CoupledChart.olean" "$scratch/audit"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dep in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    export LEAN_PATH="$LEAN_PATH:$dep"
done
"$lean" -DwarningAsError=true -o "$scratch/CoupledChart.olean" CoupledChart.lean
"$lean" -DwarningAsError=true AuditCoupledChart.lean > "$scratch/audit"
cmp "$scratch/audit" lean-audit.txt
"$python" -B - "$scratch/audit" <<'PY'
from pathlib import Path
import re
import sys

source = Path('CoupledChart.lean').read_text()
assert not re.search(r'\b(sorry|admit|axiom|native_decide)\b', source)
theorems = re.findall(r'^theorem (\w+)', source, re.M)
audit = Path(sys.argv[1]).read_text().strip()
rows = list(re.finditer(r"'KAM\.CoupledChart\.(\w+)' depends on axioms: \[([^\]]+)\]", audit))
assert len(theorems) == len(set(theorems)) == len(rows) == 19
assert [row.group(1) for row in rows] == theorems
assert '\n'.join(row.group() for row in rows) == audit
standard = {'propext', 'Classical.choice', 'Quot.sound'}
assert all(set(re.split(r',\s*', row.group(2))) <= standard for row in rows)
print('Verified 19 public Lean statements with only standard axioms.')
PY
