#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:12:00
#SBATCH --job-name=kam-e277-cross-corpus-rounding
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
manifest=$2
out=$3
parent=/blue/uf-dsi/rvalle1
e229="$parent/kam_e229_modern_qk_20261202_v1"
e249="$parent/kam_e249_wt103_key_replication_20261202_v1"
e269="$parent/kam_e269_wiki_downstream_rounding_20261202_v1"
e243="$parent/kam_e243_wt103_key_replication_20261202_v1"
history=/blue/bala1s/rvalle1/kam_tinystories_l4_pilot_dec01_v1/historical
meta="$parent/kam_tinystories_representation_dec01_v1/manifest.json"
cd "$stage"
printf '%s  E277_STAGE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c E277_STAGE.sha256 --quiet
(cd "$e269/stage-v1"
 printf '%s  E269_STAGE.sha256\n' b361db3ba1c54ec50204cfa2af90abbe06a46890a103e0df97b24a487b6ac5b1 | sha256sum -c --quiet
 sha256sum -c E269_STAGE.sha256 --quiet
 sha256sum -c E262_STAGE.sha256 --quiet)
(cd "$e229/fit-stage-v1"
 printf '%s  E229_FIT_STAGE.sha256\n' c6e3e9e96537bea8a47753a1b9a51ee430e6c60fbbef2ed2941f2b0b5684c6c2 | sha256sum -c --quiet
 sha256sum -c E229_FIT_STAGE.sha256 --quiet)
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$e269/stage-v1:$e229/fit-stage-v1"
exec python -B "$stage/run_e277.py" --out "$out" --tiny-base "$e229" \
    --source-receipt "$e249/qualified-v1/qualification.json" --development-file "$e249/qualified-v1/fit-private/development-windows.u8" \
    --history "$history" --history-manifest "$meta" --fit-release "$e249/fit-audit-v1/fit-release.json" \
    --fit-root "$e249/fits-v1" --generated-receipt "$e243/generated-v1/generated-admission.json" \
    --e269-aggregate "$e269/output-v1/aggregate.json" --config-sha256 d812a5819e49615db0d5845840a5d732890fafd6e4f6410a4fba8bf028ee2f82 \
    --source-sha256 02cbad09e842e0307fa3e2a61a53b1a33310d632f37e5b15307608a0f07ee14f \
    --fit-release-sha256 a93b4237a3e49cc77f8507d9cd3b5cdf7c435a5e72d54654c2152923d1fffe64 \
    --generated-sha256 b8634d339e1532d81fd23b71aa5d7c59ff5f4533a90c2792e67aeb6ec75f98bb
