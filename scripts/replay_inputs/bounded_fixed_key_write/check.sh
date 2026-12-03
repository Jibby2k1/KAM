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
    with tempfile.TemporaryDirectory(prefix='e712-mathlib-index-') as temporary:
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
    sha256sum -c E712_FORMAL.sha256
else
    shasum -a 256 -c E712_FORMAL.sha256
fi

umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-bounded-write-e712.XXXXXX")
trap 'rm -f "$scratch"/*.olean "$scratch/audit" "$scratch/generated"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dep in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    export LEAN_PATH="$LEAN_PATH:$dep"
done
for module in RadialRefitTangent FixedKeyMoments FixedKeyContraction FixedKeySoftmax; do
    "$lean" -DwarningAsError=true -o "$scratch/$module.olean" "inherited/$module.lean"
done
for module in CenteredRange DirectionalTaylor QueryBall ScalarControl; do
    "$lean" -DwarningAsError=true -o "$scratch/$module.olean" "$module.lean"
done
"$lean" -DwarningAsError=true AuditBoundedFixedKeyWrite.lean > "$scratch/audit"
cmp "$scratch/audit" lean-audit.txt

"$python" -B - "$scratch/audit" <<'PY'
from hashlib import sha256
from pathlib import Path
import re
import sys

inherited={'inherited/FixedKeyContraction.lean': '9b114ce3e094c9b9576666a485033db73bfe473e574abff32567f0596cbdde28', 'inherited/FixedKeyMoments.lean': '006a9de4b5fa0d2f313af65627e56855f241512905dc26b31e53854e57472543', 'inherited/FixedKeySoftmax.lean': 'fece38426565289d67231dd4a15a7a5a3e8292bb95b807a59b5a43d4ff317433', 'inherited/RadialRefitTangent.lean': '80885ca17f3c54e51642dc134f7354f30a941c1cebdc6e5f3b0314e8073d9b83'}
assert all(sha256(Path(name).read_bytes()).hexdigest()==digest for name,digest in inherited.items())

modules=("CenteredRange","DirectionalTaylor","QueryBall","ScalarControl")
source="\n".join(Path(module+".lean").read_text() for module in modules)
assert not re.search(r"\b(sorry|admit|axiom|native_decide)\b",source)
theorems=re.findall(r"^theorem (\w+)",source,re.M)
audit=Path(sys.argv[1]).read_text().strip()
rows=list(re.finditer(r"'KAM\.BoundedFixedKeyWrite\.(\w+)' depends on axioms: \[([^\]]+)\]",audit))
assert len(theorems)==len(set(theorems))==len(rows)==20
assert [row.group(1) for row in rows]==theorems
assert "\n".join(row.group() for row in rows)==audit
standard={"propext","Classical.choice","Quot.sound"}
assert all(set(re.split(r",\s*",row.group(2)))<=standard for row in rows)
print("Verified 20 public Lean theorems with only standard axioms.")
PY
"$python" -B fixture_e712.py > "$scratch/generated"
cmp "$scratch/generated" generated.safe.json
printf '%s\n' 'Reproduced exact rational moment, tangent support and scalar exclusion fixtures.'
