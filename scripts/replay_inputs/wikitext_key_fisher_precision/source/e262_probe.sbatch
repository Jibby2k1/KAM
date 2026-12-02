#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:12:00
#SBATCH --job-name=kam-e262-key-precision
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
stage_sha=$2
out=$3
source_receipt=$4
devpanel=$5
root=/blue/uf-dsi/rvalle1/kam_e249_wt103_key_replication_20261202_v1
timing=/blue/uf-dsi/rvalle1/kam_e243_wt103_key_replication_20261202_v1/generated-v1/generated-admission.json
history=/blue/bala1s/rvalle1/kam_tinystories_l4_pilot_dec01_v1/historical
history_meta=/blue/uf-dsi/rvalle1/kam_tinystories_representation_dec01_v1/manifest.json
cd "$stage"
printf '%s  E262_STAGE.sha256\n' "$stage_sha" | sha256sum -c --quiet
sha256sum -c --quiet E262_STAGE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec python -B probe_e262.py --out "$out" --source-receipt "$source_receipt" --development-file "$devpanel" \
    --history "$history" --history-manifest "$history_meta" --fit-release "$root/fit-audit-v1/fit-release.json" \
    --fit-root "$root/fits-v1" --generated-receipt "$timing" \
    --lock-sha256 a46a46cf837ed8dd7b2ea0678aeeeba920f917fda7c6896fefe2f22cba1ee61c \
    --config-sha256 d812a5819e49615db0d5845840a5d732890fafd6e4f6410a4fba8bf028ee2f82 \
    --source-sha256 02cbad09e842e0307fa3e2a61a53b1a33310d632f37e5b15307608a0f07ee14f \
    --fit-release-sha256 a93b4237a3e49cc77f8507d9cd3b5cdf7c435a5e72d54654c2152923d1fffe64 \
    --generated-sha256 b8634d339e1532d81fd23b71aa5d7c59ff5f4533a90c2792e67aeb6ec75f98bb
