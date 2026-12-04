#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE
phase=${1:?}
stage_pin=${2:?}
[[ "$stage_pin" =~ ^[a-f0-9]{64}$ ]]
stage=$SLURM_SUBMIT_DIR
work=/blue/uf-dsi/$USER
prior=/blue/bala1s/$USER
stock=$work/kam_nq_upstream_native_v1
issuer=$work/kam_nq_upstream_issuer_v1
wire=$issuer/capsule/development-capsule.private.json
review=$stock/owner-review-54136619/review.safe.json
protocol_sha=56ed4673639fee17599b5f32fd38ee341977f3e6c6c88a9f8bdf53cfa66d39ae
stock_pin=c9ca2ec6a7776df2390e0eeca3abe625faf60149b5edd4c3eab53f7728943db8
stock_owner=3e4ec371b2f2133d766938c3ff80b450ab439c76d1746ee2c08c9142b669e68b
runtime_pin=9b7411f2fddfd5b0af893684d74a67eae67813e5388c434aae33f30f2aac1246
issuer_pin=09ab179895e4c61c8f300f2f5bb2cb392a8a86e28c071ca2b61f0c8a473e68db
wire_pin=76895dec1cd98dadeec684a3e7f9fdcf275d596ce3bcffcfff22b9cb971c964d
review_pin=272005bade6e12b9980f05ce39b7f15bc859d1d8bf0ba3b3469eafd016a2354a
cd "$stage"
printf '%s  %s\n' "$stage_pin" SOURCE.sha256 "$protocol_sha" PROTOCOL.md "$stock_pin" "$stock/SOURCE.sha256" \
  "$stock_owner" "$stock/score/OWNER.sha256" "$runtime_pin" "$stock/ARCHIVED_NATIVE.sha256" \
  "$issuer_pin" "$issuer/SOURCE.sha256" "$wire_pin" "$wire" "$review_pin" "$review" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$stock" && sha256sum --strict --quiet -c SOURCE.sha256 && sha256sum --strict --quiet -c ARCHIVED_NATIVE.sha256)
(cd "$stock/score" && sha256sum --strict --quiet -c OWNER.sha256)
(cd "$issuer" && sha256sum --strict --quiet -c SOURCE.sha256)

module load pytorch/2.8.0
source "$work/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$stage:$stock:$stock/score:$issuer:$stock/archived-native/scripts:$stock/archived-native"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

if [[ "$phase" == issue ]]; then
  [[ $# == 2 ]]
  python -B -W error "$stage/fixture_issue_source_spans.py"
  python -B -W error "$stage/fixture_source_span.py"
  exec python -B "$stage/issue_source_spans.py" --protocol "$stage/PROTOCOL.md" --wire "$wire" \
    --archive "$prior/kam_nq_wide_probe_nov30_v1" --key "$issuer/owner-project.key" --out "$stage/issue-$SLURM_JOB_ID"
fi

case "${SLURM_ARRAY_TASK_ID-}" in
  0) seed=731201 ;;
  1) seed=731211 ;;
  2) seed=731221 ;;
  *) exit 64 ;;
esac
issuer_job=${3:?}
range_pin=${4:?}
receipt_pin=${5:?}
[[ "$issuer_job" =~ ^[1-9][0-9]*$ && "$range_pin" =~ ^[a-f0-9]{64}$ && "$receipt_pin" =~ ^[a-f0-9]{64}$ ]]
extra=()
case "$phase" in
  canary) [[ $# == 5 ]] ;;
  span)
    [[ $# == 7 && "$6" =~ ^[1-9][0-9]*$ && "$7" =~ ^[a-f0-9]{64}$ ]]
    sacct -X -n -P -j "$6" -o JobIDRaw,State,ExitCode |
      awk -F '|' -v id="$6" '$1 == id && $2 == "COMPLETED" && $3 == "0:0" {n++} END {if (n != 1) exit 65}'
    extra=(--canary-sha256 "$7")
    ;;
  *) exit 64 ;;
esac
issue_path="$stage/issue-$issuer_job"
exec python -B "$stage/run_source_span.py" --stage "$stock" --output-root "$stage" --root "$prior/kam_llama3_factorial_v1" \
  --work "$prior/kam_live_token_factorial_nov28_v1" --protocol "$stage/PROTOCOL.md" --wire "$wire" --stock-review "$review" \
  --fit-authority "$stock/fit-authority.json" --range-capsule "$issue_path/development-spans.private.json" \
  --range-receipt "$issue_path/development-spans.safe.json" --source-manifest-sha256 "$stock_pin" \
  --range-capsule-sha256 "$range_pin" --range-receipt-sha256 "$receipt_pin" --seed "$seed" --phase "$phase" "${extra[@]}"
