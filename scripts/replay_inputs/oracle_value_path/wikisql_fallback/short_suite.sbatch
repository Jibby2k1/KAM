#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256
seeds=(731201 731211 731221)
id=${SLURM_ARRAY_TASK_ID:?Missing array index}
[[ $id =~ ^[0-2]$ ]]

bash "$stage/native.sbatch" "$stage" short_competence
touch "competence-${seeds[id]}.done"

# Bound the time spent retaining a GPU while other allocations start.
for ((attempt=0; attempt<50; attempt++)); do
    if [[ -f competence-731201.done && -f competence-731211.done && -f competence-731221.done ]]; then
        break
    fi
    sleep 1
done
if [[ ! -f competence-731201.done || ! -f competence-731211.done || ! -f competence-731221.done ]]; then
    printf 'The other fits are still queued. Continue the frozen protocol after all three complete.\n'
    exit 0
fi

(
    flock -w 20 9
    if [[ ! -e short_competence.safe.json ]]; then
        bash "$stage/native.sbatch" "$stage" reduce-short_competence
    fi
) 9>short-competence.lock

decision=$(/usr/bin/python3 -B -c 'import json; print(json.load(open("short_competence.safe.json"))["short_oracle_replay_authorized"] is True)')
if [[ $decision == True ]]; then
    exec bash "$stage/native.sbatch" "$stage" short-intervention
fi
printf 'Flash competence criterion did not pass.\n'
