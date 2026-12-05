#!/usr/bin/env bash
set -euo pipefail
umask 077
stage="${1:?}"
cd "$stage"
mkdir -p logs weights results
pc=(-p hpg-default -A uf-dsi -q uf-dsi --cpus-per-task=2 --mem=10G)
pg=(-p hpg-turin -A uf-dsi -q uf-dsi --cpus-per-task=2 --mem=14G --gres=gpu:l4:1)
log=(--output="$stage/logs/%x-%A-%a.out" --error="$stage/logs/%x-%A-%a.log")
panel=$(sbatch --parsable "${pc[@]}" "${log[@]}" --time=00:12:00 --job-name=dup-panel worker.sbatch "$stage" panel)
fixture=$(sbatch --parsable "${pg[@]}" "${log[@]}" --time=00:12:00 --job-name=dup-fixture --dependency="afterok:$panel" worker.sbatch "$stage" fixture)
fit=$(sbatch --parsable "${pg[@]}" "${log[@]}" --time=00:22:00 --job-name=dup-fit --array=0-8%6 --dependency="afterok:$fixture" worker.sbatch "$stage" fit)
seal=$(sbatch --parsable "${pc[@]}" "${log[@]}" --time=00:08:00 --job-name=dup-seal --dependency="afterok:$fit" worker.sbatch "$stage" seal)
held=$(sbatch --parsable "${pg[@]}" "${log[@]}" --time=00:22:00 --job-name=dup-held --array=0-8%6 --dependency="afterok:$seal" worker.sbatch "$stage" held)
printf 'panel %s\nfixture %s\nfit %s\nseal %s\nheld %s\n' "$panel" "$fixture" "$fit" "$seal" "$held" | tee jobs.safe.txt
