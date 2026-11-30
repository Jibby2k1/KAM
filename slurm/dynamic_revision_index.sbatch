#!/usr/bin/env bash
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
work="$root/kam_dynamic_revision_index_nov30_v1"
cd "$work"
seed=(741885 230619 795173 923918)
selected="${seed[SLURM_ARRAY_TASK_ID]}"
exec python3 -B benchmark_kam_dynamic_revision_index.py "$root/kam_live_revision_index_nov30_v1/fed-vintage-catalog.json" \
    eurostat-unemployment.json "dynamic-revision-$selected.json" --seed "$selected" --queries 20000
