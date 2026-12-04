#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE

phase=${1:?}
new_source=${2:?}
[[ "$new_source" =~ ^[a-f0-9]{64}$ ]]
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
historical=/blue/bala1s/$USER
stock=$base/kam_nq_upstream_native_v1
wire=$base/kam_nq_upstream_issuer_v1/capsule/development-capsule.private.json
review=$stock/owner-review-54136619/review.safe.json
protocol_sha=062700ac1eae236e54129d79d77c6c26c15ece38a1f7db5d89ae549393dd56d3
stock_source=c9ca2ec6a7776df2390e0eeca3abe625faf60149b5edd4c3eab53f7728943db8
stock_owner=3e4ec371b2f2133d766938c3ff80b450ab439c76d1746ee2c08c9142b669e68b
stock_runtime=9b7411f2fddfd5b0af893684d74a67eae67813e5388c434aae33f30f2aac1246
wire_sha=76895dec1cd98dadeec684a3e7f9fdcf275d596ce3bcffcfff22b9cb971c964d
review_sha=272005bade6e12b9980f05ce39b7f15bc859d1d8bf0ba3b3469eafd016a2354a
cd "$stage"
printf '%s  %s\n' "$new_source" SOURCE.sha256 "$protocol_sha" PROTOCOL.md \
  "$stock_source" "$stock/SOURCE.sha256" "$stock_owner" "$stock/score/OWNER.sha256" \
  "$stock_runtime" "$stock/ARCHIVED_NATIVE.sha256" "$wire_sha" "$wire" "$review_sha" "$review" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$stock" && sha256sum --strict --quiet -c SOURCE.sha256 && sha256sum --strict --quiet -c ARCHIVED_NATIVE.sha256)
(cd "$stock/score" && sha256sum --strict --quiet -c OWNER.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$stage:$stock:$stock/score:$stock/archived-native/scripts:$stock/archived-native"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
args=(--stage "$stock" --protocol "$stage/PROTOCOL.md" --protocol-sha256 "$protocol_sha"
      --source-manifest-sha256 "$stock_source" --wire "$wire" --wire-sha256 "$wire_sha"
      --fit-authority "$stock/fit-authority.json" --stock-review "$review")

if [[ "$phase" == preflight ]]; then
  [[ $# == 2 ]]
  python -B -W error "$stage/fixture_cube_hooks.py"
  python -B -W error "$stage/fixture_component_cube.py"
  exec python -B "$stage/cube_preflight.py" "${args[@]}" --out "$stage/preflight-$SLURM_JOB_ID"
fi

case "${SLURM_ARRAY_TASK_ID-}" in
  0) seed=731201 ;;
  1) seed=731211 ;;
  2) seed=731221 ;;
  *) exit 64 ;;
esac
preflight_job=${3:?}
preflight_sha=${4:?}
plan_sha=${5:?}
[[ "$preflight_job" =~ ^[1-9][0-9]*$ && "$preflight_sha" =~ ^[a-f0-9]{64}$ && "$plan_sha" =~ ^[a-f0-9]{64}$ ]]
launch=()
case "$phase" in
  canary)
    [[ $# == 5 ]]
    ;;
  cube)
    [[ $# == 7 && "$6" =~ ^[1-9][0-9]*$ && "$7" =~ ^[a-f0-9]{64}$ ]]
    sacct -X -n -P -j "$6" -o JobIDRaw,State,ExitCode |
      awk -F '|' -v id="$6" '$1 == id && $2 == "COMPLETED" && $3 == "0:0" {n++} END {if (n != 1) exit 65}'
    launch=(--canary-sha256 "$7")
    ;;
  *) exit 64 ;;
esac
preflight="$stage/preflight-$preflight_job"
exec python -B "$stage/run_component_cube.py" "${args[@]}" "${launch[@]}" --phase "$phase" --seed "$seed" \
  --output-root "$stage" --root "$historical/kam_llama3_factorial_v1" --work "$historical/kam_live_token_factorial_nov28_v1" \
  --preflight "$preflight/preflight.safe.json" --preflight-sha256 "$preflight_sha" \
  --plan "$preflight/cube-plan-$seed.private.pt" --plan-sha256 "$plan_sha"
