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
    with tempfile.TemporaryDirectory(prefix='e715-mathlib-index-') as temporary:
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
    sha256sum -c E715_FORMAL.sha256
else
    shasum -a 256 -c E715_FORMAL.sha256
fi

umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-observation-write-e715.XXXXXX")
trap 'rm -f "$scratch"/*.olean "$scratch/audit" "$scratch/generated"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dep in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    export LEAN_PATH="$LEAN_PATH:$dep"
done
for module in OffsetSigns HeldMass HeldWrite OffsetWorlds; do
    "$lean" -DwarningAsError=true -o "$scratch/$module.olean" "inherited/$module.lean"
done
for module in FiniteObservation IntervalMinimax FixedWinnerControl; do
    "$lean" -DwarningAsError=true -o "$scratch/$module.olean" "$module.lean"
done
"$lean" -DwarningAsError=true AuditObservationWriteRisk.lean > "$scratch/audit"
cmp "$scratch/audit" lean-audit.txt

"$python" -B - "$scratch/audit" <<'PY'
from hashlib import sha256
from pathlib import Path
import re
import sys

inherited={'inherited/HeldMass.lean': '078f87821407f0cf425c5f152490a2f19bcb68163fc67296ea747f7aa8e9db44', 'inherited/HeldWrite.lean': 'a1ca7f493f6bf009ff4ce300a70e1907dfda3e9d6f3a8c301d9add63109429b3', 'inherited/OffsetSigns.lean': 'a35a6d72d5f799c9040b56c49e26264a2ee5d217e9cac54aa6cdf6b413db6dd9', 'inherited/OffsetWorlds.lean': '2c721e1794ea799024c19db85b158114060e1815aba0ac64ca77c41a27dd2607'}
assert all(sha256(Path(name).read_bytes()).hexdigest()==digest for name,digest in inherited.items())

modules=("FiniteObservation","IntervalMinimax","FixedWinnerControl")
source="\n".join(Path(module+".lean").read_text() for module in modules)
assert not re.search(r"\b(sorry|admit|axiom|native_decide)\b",source)
theorems=re.findall(r"^theorem (\w+)",source,re.M)
audit=Path(sys.argv[1]).read_text().strip()
rows=list(re.finditer(r"'KAM\.ObservationWriteRisk\.(\w+)' depends on axioms: \[([^\]]+)\]",audit))
assert len(theorems)==len(set(theorems))==len(rows)==28
assert [row.group(1) for row in rows]==theorems
assert "\n".join(row.group() for row in rows)==audit
standard={"propext","Classical.choice","Quot.sound"}
assert all(set(re.split(r",\s*",row.group(2)))<=standard for row in rows)
print("Verified 28 public Lean theorems with only standard axioms.")
PY
"$python" -B fixture_e715.py > "$scratch/generated"
cmp "$scratch/generated" generated.safe.json
printf '%s\n' 'Reproduced exact finite risk, open-interval and fixed-winner fixtures.'
