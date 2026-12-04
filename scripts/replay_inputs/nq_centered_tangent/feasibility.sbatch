#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE

[[ $# == 1 ]]
centered_manifest=$1
[[ "$centered_manifest" =~ ^[a-f0-9]{64}$ ]]
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
stock=$base/kam_nq_upstream_native_v1
wire=$base/kam_nq_upstream_issuer_v1/capsule/development-capsule.private.json
review=$stock/owner-review-54136619/review.safe.json
protocol_sha=411a78952c95ea626ab1a8ab712659db558265bae47c61b4e9bd3939111ce7ae
source_sha=c9ca2ec6a7776df2390e0eeca3abe625faf60149b5edd4c3eab53f7728943db8
wire_sha=76895dec1cd98dadeec684a3e7f9fdcf275d596ce3bcffcfff22b9cb971c964d
review_sha=272005bade6e12b9980f05ce39b7f15bc859d1d8bf0ba3b3469eafd016a2354a
owner_sha=3e4ec371b2f2133d766938c3ff80b450ab439c76d1746ee2c08c9142b669e68b

cd "$stage"
printf '%s  %s\n' "$centered_manifest" SOURCE.sha256 "$protocol_sha" PROTOCOL.md \
  "$source_sha" "$stock/SOURCE.sha256" "$wire_sha" "$wire" "$review_sha" "$review" "$owner_sha" "$stock/score/OWNER.sha256" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$stock" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$stock/score" && sha256sum --strict --quiet -c OWNER.sha256)

seeds=(731201 731211 731221)
jobs=(54136146 54136147 54136148)
pins=(41e770edd0b2b50215da7bda94fa6d8354c94db6b849c43c3402189501c89468
      9cae90c12e2e67be722550e1cb9192f8abbdc1a3942b9ca72618e1488cd0a3e7
      391953c1f8e5342843c549779e91503bc2f309f4e4ede7cb27d4739236d181da)
fits=()
for index in 0 1 2; do
  raw=${jobs[$index]}
  sacct -X -n -P -j "$raw" -o JobIDRaw,State,ExitCode,Account,Partition,AllocTRES |
    awk -F '|' -v id="$raw" '$1 == id && $2 == "COMPLETED" && $3 == "0:0" && $4 != "bala1s" && $5 == "hpg-rtx6000" && $6 ~ /(^|,)gres\/gpu=1(,|$)/ {n++} END {if (n != 1) exit 65}'
  fits+=(--fit "${seeds[$index]}" "${pins[$index]}" "$raw")
done

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage:$stock:$stock/score"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python -B -W error "$stage/fixture_feasibility.py"
python -B "$stage/feasibility.py" --stage "$stock" --protocol "$stage/PROTOCOL.md" --protocol-sha256 "$protocol_sha" \
  --source-manifest-sha256 "$source_sha" --wire "$wire" --wire-sha256 "$wire_sha" \
  --fit-authority "$stock/fit-authority.json" --prior-review "$review" --prior-review-sha256 "$review_sha" \
  "${fits[@]}" --out "$stage/feasibility-$SLURM_JOB_ID.safe.json"
