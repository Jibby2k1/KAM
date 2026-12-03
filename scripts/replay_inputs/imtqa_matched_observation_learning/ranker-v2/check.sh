#!/bin/sh
set -eu
cd "$(dirname "$0")"
py=${1:?Python 3.11 and NumPy required}
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c E668_RANKER_STAGE.sha256
else
    shasum -a 256 -c E668_RANKER_STAGE.sha256
fi
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-e668-ranker.XXXXXX")
trap 'rm -f "$scratch/small" "$scratch/full" "$scratch/custody"; rmdir "$scratch"' EXIT
"$py" -B fixture_e668.py > "$scratch/small"
"$py" -B fixture_e668.py --full > "$scratch/full"
"$py" -B fixture_custody_e668.py > "$scratch/custody"
cmp generated-custody.safe.json "$scratch/custody"
"$py" -B - "$scratch/small" "$scratch/full" <<'PY_VERIFY'
import json,sys
for filename,old_name in zip(sys.argv[1:],('generated-small.fixed.json','generated-full.fixed.json'),strict=True):
    new=json.load(open(filename))
    old=json.load(open(old_name))
    for field in ('generated_only','native_data_and_models_read','fixed_fit_requests',
                  'logical_fit_candidate_occurrences','point_matmul_exact_rational_rechecks',
                  'shared_chart_width','arms','centered_rms_boundary_and_gap_admitted_all_three',
                  'spectral_block_and_uncertainty_replayed','original_fsum_base_exact_and_complete_rank_comparator'):
        assert new[field]==old[field]
    assert new['fit_report_generated']['pairwise_realized_fit_rms_relative_spread_upper']<=1e-6
    assert all(arm['certified_loss_gap_upper']<=1e-7 and arm['realized_centered_fit_rms_matches_radius']
               for arm in new['fit_report_generated']['arms'].values())
print('Reproduced the exact numerical, full-scope and owner-custody generated gates.')
PY_VERIFY
