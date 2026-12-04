#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE

[[ $# == 1 ]]
new_source=$1
[[ "$new_source" =~ ^[a-f0-9]{64}$ ]]
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
stock=$base/kam_nq_upstream_native_v1
tangent=$base/kam_nq_centered_tangent_v1
work=/blue/bala1s/$USER/kam_live_token_factorial_nov28_v1
wire=$base/kam_nq_upstream_issuer_v1/capsule/development-capsule.private.json
review=$stock/owner-review-54136619/review.safe.json
protocol_sha=99e2216048145f7ffb2c631f22f1132d9c1aa8052baa2e4aed58cc2cdf56a64d
stock_source=c9ca2ec6a7776df2390e0eeca3abe625faf60149b5edd4c3eab53f7728943db8
tangent_source=28fbffb0718fa28735234200f7b18c7913fbf9e9a3df31e17f687e84f2c610d0
stock_owner=3e4ec371b2f2133d766938c3ff80b450ab439c76d1746ee2c08c9142b669e68b
stock_runtime=9b7411f2fddfd5b0af893684d74a67eae67813e5388c434aae33f30f2aac1246
wire_sha=76895dec1cd98dadeec684a3e7f9fdcf275d596ce3bcffcfff22b9cb971c964d
review_sha=272005bade6e12b9980f05ce39b7f15bc859d1d8bf0ba3b3469eafd016a2354a
cd "$stage"
printf '%s  %s\n' "$new_source" SOURCE.sha256 "$protocol_sha" PROTOCOL.md \
  "$stock_source" "$stock/SOURCE.sha256" "$tangent_source" "$tangent/SOURCE.sha256" \
  "$stock_owner" "$stock/score/OWNER.sha256" "$stock_runtime" "$stock/ARCHIVED_NATIVE.sha256" \
  "$wire_sha" "$wire" "$review_sha" "$review" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$stock" && sha256sum --strict --quiet -c SOURCE.sha256 && sha256sum --strict --quiet -c ARCHIVED_NATIVE.sha256)
(cd "$stock/score" && sha256sum --strict --quiet -c OWNER.sha256)
(cd "$tangent" && sha256sum --strict --quiet -c SOURCE.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$stage:$stock:$stock/score:$tangent:$stock/archived-native/scripts:$stock/archived-native"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python -B -W error "$stage/fixture_owner_shared_writes.py"
python -B -W error "$stage/fixture_shared_evidence.py"
out="$stage/owner-$SLURM_JOB_ID"
mkdir -m 700 "$out"
chmod g-s "$out"
python -B "$stage/owner_shared_writes.py" --stage "$stock" --protocol "$stage/PROTOCOL.md" --protocol-sha256 "$protocol_sha" \
  --source-manifest-sha256 "$stock_source" --wire "$wire" --wire-sha256 "$wire_sha" \
  --fit-authority "$stock/fit-authority.json" --prior-review "$review" --prior-review-sha256 "$review_sha" \
  --fit 731201 41e770edd0b2b50215da7bda94fa6d8354c94db6b849c43c3402189501c89468 54136146 \
  --fit 731211 9cae90c12e2e67be722550e1cb9192f8abbdc1a3942b9ca72618e1488cd0a3e7 54136147 \
  --fit 731221 391953c1f8e5342843c549779e91503bc2f309f4e4ede7cb27d4739236d181da 54136148 \
  --work "$work" --capsule "$out/writes.private.npz" --receipt "$out/extraction.safe.json"
capsule_sha=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["capsule_sha256"])' "$out/extraction.safe.json")
[[ "$capsule_sha" =~ ^[a-f0-9]{64}$ ]]
for replay in primary independent; do
  [[ "$replay" == primary ]] || export PYTHONHASHSEED=797
  python -B "$stage/shared_evidence.py" --capsule "$out/writes.private.npz" --capsule-sha256 "$capsule_sha" \
    --protocol "$stage/PROTOCOL.md" --protocol-sha256 "$protocol_sha" --out "$out/$replay.safe.json"
done
cmp "$out/primary.safe.json" "$out/independent.safe.json"
sha256sum "$out/primary.safe.json"
