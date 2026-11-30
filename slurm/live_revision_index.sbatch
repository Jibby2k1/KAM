#!/usr/bin/env bash
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G

set -euo pipefail
work="${KAM_HPG_ROOT:?}/kam_live_revision_index_nov30_v1"
cd "$work"
seeds=(741885 230619 795173 923918)
seed="${seeds[SLURM_ARRAY_TASK_ID]}"
exec python3 -B benchmark_kam_live_revision_index.py fed-vintage-catalog.json "live-revision-$seed.json" \
    --seed "$seed" --queries 20000
