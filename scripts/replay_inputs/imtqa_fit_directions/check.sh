#!/bin/sh
set -eu
cd "$(dirname "$0")"
p670_py=${1:?Python 3.11 and NumPy required}
p670_parent=${2:?Exact E668 ranker v2 source directory}
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c E670_STAGE.sha256
else
    shasum -a 256 -c E670_STAGE.sha256
fi
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-e670-replay.XXXXXX")
trap 'rm -f "$scratch/generated" "$scratch/custody"; rmdir "$scratch"' EXIT
"$p670_py" -B fixture_e670.py --e668-ranker "$p670_parent" > "$scratch/generated"
"$p670_py" -B fixture_custody_e670.py > "$scratch/custody"
"$p670_py" -B - "$scratch/generated" "$scratch/custody" <<'PY_CHECK'
from pathlib import Path
import json,sys

reference=json.loads(Path('generated-e670.safe.json').read_bytes())
result=json.loads(Path(sys.argv[1]).read_bytes())
for key,val in reference.items():
    if key not in ('elapsed_s','diagnostic'):
        assert result[key]==val
for key in ('fit_gadgets','fit_questions','fit_banks','chart_width','e667_exact_scalar_identities',
            'candidate_occurrences','e667_gadgets_with_nonzero_diagonal_switch','archived_fit_norm_intervals_replayed'):
    assert result['diagnostic'][key]==reference['diagnostic'][key]
assert json.loads(Path(sys.argv[2]).read_bytes())=={
    'generated_authorization_cases':5,'fit_prospect_and_lock_pinned_before_any_role':True,
    'actual_owner_roles_or_model_assets_opened':0}
print('Reproduced exact E670 fit-only switching, norm, alignment and authorization checks.')
PY_CHECK
