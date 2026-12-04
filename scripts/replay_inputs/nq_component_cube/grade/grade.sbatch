#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE
[[ $# == 7 && "$1" =~ ^[a-f0-9]{64}$ ]]
grader_source=$1
shift
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
stock=$base/kam_nq_upstream_native_v1
cube=$base/kam_nq_component_cube_v1
wire=$base/kam_nq_upstream_issuer_v1/capsule/development-capsule.private.json
review=$stock/owner-review-54136619/review.safe.json
reference=$base/kam_nq_upstream_reference_v1/base-reference.safe.json
preflight=$cube/preflight-54138157/preflight.safe.json
protocol_sha=062700ac1eae236e54129d79d77c6c26c15ece38a1f7db5d89ae549393dd56d3
cube_source=167d794d92bd78f130558df5dbf05b40b33cdd2e6f7fadb613a709266b7e6016
stock_source=c9ca2ec6a7776df2390e0eeca3abe625faf60149b5edd4c3eab53f7728943db8
stock_owner=3e4ec371b2f2133d766938c3ff80b450ab439c76d1746ee2c08c9142b669e68b
wire_sha=76895dec1cd98dadeec684a3e7f9fdcf275d596ce3bcffcfff22b9cb971c964d
review_sha=272005bade6e12b9980f05ce39b7f15bc859d1d8bf0ba3b3469eafd016a2354a
reference_sha=524c48bf70c2dd2511adc38a91d39935c6d7a8df7c4d925821544836710ac9b6
preflight_sha=ea11ad64ad048215ab0946d5a1eee5b25fdb172f0bf3b042914723c1d7f8a31c
cd "$stage"
printf '%s  %s\n' "$grader_source" SOURCE.sha256 "$cube_source" "$cube/SOURCE.sha256" "$stock_source" "$stock/SOURCE.sha256" \
  "$stock_owner" "$stock/score/OWNER.sha256" "$protocol_sha" "$cube/PROTOCOL.md" "$wire_sha" "$wire" "$review_sha" "$review" \
  "$reference_sha" "$reference" "$preflight_sha" "$preflight" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$cube" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$stock" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$stock/score" && sha256sum --strict --quiet -c OWNER.sha256)

seeds=(731201 731211 731221)
canaries=(54138457 54138458 54138459)
canary_shas=(0289ddbed91531b071b819557822a33bf58b78369ba76c1d74dce5bbb296f0d2
             1439255b466922928e33f2ec36455c7d4bc96cca73c4abcd9a4c56dbd491412f
             fd91e7c3cf573e7c0c3c79dea2b28472e437d23ada01f070749224436b9091d1)
args=()
for index in 0 1 2; do
  job=$1
  sha=$2
  shift 2
  [[ "$job" =~ ^[1-9][0-9]*$ && "$sha" =~ ^[a-f0-9]{64}$ ]]
  sacct -X -n -P -j "$job" -o JobIDRaw,State,ExitCode,Account,Partition,AllocTRES |
    awk -F '|' -v id="$job" '$1 == id && $2 == "COMPLETED" && $3 == "0:0" && $4 != "bala1s" && $5 == "hpg-rtx6000" && $6 ~ /(^|,)gres\/gpu=1(,|$)/ {n++} END {if (n != 1) exit 65}'
  args+=(--fit "${seeds[$index]}" "$sha" "$job" "${canary_shas[$index]}" "${canaries[$index]}")
done

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$stage:$cube:$stock:$stock/score" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python -B -W error "$stage/fixture_component_grade.py"
exec python -B "$stage/reduce_component_cube.py" --stage "$stock" --protocol "$cube/PROTOCOL.md" --protocol-sha256 "$protocol_sha" \
  --source-manifest-sha256 "$stock_source" --wire "$wire" --wire-sha256 "$wire_sha" --fit-authority "$stock/fit-authority.json" \
  --stock-review "$review" --output-root "$cube" --preflight "$preflight" --preflight-sha256 "$preflight_sha" \
  --base-reference "$reference" "${args[@]}" --out "$stage/cube-result-$SLURM_JOB_ID.safe.json"
