#!/usr/bin/env bash
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
work="$root/kam_blocked_revision_index_nov30_v1"
cd "$work"
seeds=(741885 230619 795173 923918)
seed="${seeds[SLURM_ARRAY_TASK_ID]}"
exec python3 -B benchmark_kam_blocked_revision_index.py "$root/kam_live_revision_index_nov30_v1/fed-vintage-catalog.json" \
    "$root/kam_dynamic_revision_index_nov30_v1/eurostat-unemployment.json" "blocked-revision-$seed.json" \
    --seed "$seed" --queries 20000
