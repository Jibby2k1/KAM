#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE
[[ $# == 7 && "$1" =~ ^[a-f0-9]{64}$ ]]
grade_pin=$1
shift
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
stock=$base/kam_nq_upstream_native_v1
span=$base/kam_nq_source_span_transport_v1
wire=$base/kam_nq_upstream_issuer_v1/capsule/development-capsule.private.json
review=$stock/owner-review-54136619/review.safe.json
ranges=$span/issue-54141066
span_pin=1823e22074c037b2a0dc0b6bdde616d1af8dfbe570ba409b0c6b28b97215e491
stock_pin=c9ca2ec6a7776df2390e0eeca3abe625faf60149b5edd4c3eab53f7728943db8
stock_owner=3e4ec371b2f2133d766938c3ff80b450ab439c76d1746ee2c08c9142b669e68b
wire_pin=76895dec1cd98dadeec684a3e7f9fdcf275d596ce3bcffcfff22b9cb971c964d
review_pin=272005bade6e12b9980f05ce39b7f15bc859d1d8bf0ba3b3469eafd016a2354a
range_pin=2f71d7e71464dac63964057038ae8dc50f42ad763fb92c99eb5f07c31d488393
receipt_pin=b12a698797d07c46ad37558b1ae445547edbde439fb6577da9e9f1234b2f0bd4
cd "$stage"
printf '%s  %s\n' "$grade_pin" SOURCE.sha256 "$span_pin" "$span/SOURCE.sha256" "$stock_pin" "$stock/SOURCE.sha256" \
  "$stock_owner" "$stock/score/OWNER.sha256" "$wire_pin" "$wire" "$review_pin" "$review" \
  "$range_pin" "$ranges/development-spans.private.json" "$receipt_pin" "$ranges/development-spans.safe.json" |
  sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$span" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$stock" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$stock/score" && sha256sum --strict --quiet -c OWNER.sha256)

seeds=(731201 731211 731221)
canaries=(54141596 54141597 54141598)
canary_shas=(a90c8b717483d4534e2206cf84fa1b7ec0bbc17f3a23603d120e2226aaa66701
             19dcde2805323423936ea7caae1356fbf0ed62f8753d260d485bb29291f36c15
             2452828b1ae964ebe973f9b4ae9fbe624fbd8c7f117cae9a9c3645b5f86a3122)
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
export PYTHONPATH="$stage:$span:$stock:$stock/score" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python -B -W error "$stage/fixture_reduce_source_span.py"
exec python -B "$stage/reduce_source_span.py" --stage "$stock" --output-root "$span" --out "$stage/span-result-$SLURM_JOB_ID.safe.json" \
  --protocol "$span/PROTOCOL.md" --wire "$wire" --stock-review "$review" --fit-authority "$stock/fit-authority.json" \
  --range-capsule "$ranges/development-spans.private.json" --range-receipt "$ranges/development-spans.safe.json" \
  --source-manifest-sha256 "$stock_pin" --range-capsule-sha256 "$range_pin" --range-receipt-sha256 "$receipt_pin" "${args[@]}"
