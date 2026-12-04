#!/bin/bash
#SBATCH --job-name=quac-lineage
#SBATCH --partition=hpg-default
#SBATCH --account=uf-dsi
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00

set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""

[[ $# == 6 && "$1" =~ ^[a-f0-9]{64}$ && "$2" == f296fc6d8d5bbd6474bd97e256112f1070e0d48941a3d86a7214ee4616582ef0 ]]
stage=${SLURM_SUBMIT_DIR:?}
job=${SLURM_JOB_ID:?}
[[ "$job" =~ ^[1-9][0-9]*$ && ${SLURM_JOB_PARTITION:?} == hpg-default && ${SLURM_JOB_ACCOUNT:?} == uf-dsi ]]
[[ -z ${SLURM_JOB_GPUS:-} && -z ${SLURM_STEP_GPUS:-} && ${SLURM_GPUS:-0} == 0 ]]
[[ -d "$stage" && ! -L "$stage" && -O "$stage" && $(stat -c '%a' "$stage") == 700 ]]
[[ "$3" == /* && "$4" == /* && "$5" == /* && "$6" == /* ]]
cd "$stage"
[[ ! -L SOURCE.sha256 && ! -L run_quac_lineage.py && ! -L PROTOCOL.md ]]
printf '%s  %s\n' "$1" SOURCE.sha256 "$2" PROTOCOL.md | sha256sum --strict --quiet -c
operator_pin=$(awk '$2 == "run_quac_lineage.py" {print $1}' SOURCE.sha256)
[[ "$operator_pin" =~ ^[a-f0-9]{64}$ ]]
printf '%s  %s\n' "$operator_pin" run_quac_lineage.py | sha256sum --strict --quiet -c

exec "/blue/uf-dsi/$USER/venvs/kam/bin/python" -I -B -W error "$stage/run_quac_lineage.py" \
  --stage "$stage" --stage-sha256 "$1" --protocol-sha256 "$2" --source "$3" \
  --nq-ledger "$4" --maven-ledger "$5" --output-parent "$6" --job-id "$job"
