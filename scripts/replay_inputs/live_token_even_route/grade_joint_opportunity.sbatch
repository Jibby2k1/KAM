#!/usr/bin/env bash
set -euo pipefail
umask 077

[[ $# == 6 ]]
stage=$(cd -- "$1" && pwd -P)
array=$2
canary_job=$3
tape_pin=$4
owner=$(cd -- "$5" && pwd -P)
owner_pin=$6
[[ $array =~ ^[1-9][0-9]*$ && $canary_job =~ ^[1-9][0-9]*$ && $array != "$canary_job" ]]
[[ $tape_pin =~ ^[a-f0-9]{64}$ && $owner_pin =~ ^[a-f0-9]{64}$ ]]
cd "$stage"
[[ -O . && $(stat -c %a .) == 700 && -O $owner && $(stat -c %a "$owner") == 700 ]]
sha256sum -c --quiet SOURCE.sha256 CANARY.sha256
printf '%s  %s\n' "$owner_pin" "$owner/OWNER.sha256" "$tape_pin" JOINT_TAPES.sha256 | sha256sum -c --quiet
(cd "$owner" && sha256sum -c --quiet OWNER.sha256)
sha256sum -c --quiet JOINT_TAPES.sha256

seeds=(731201 731211 731221)
canary=joint-opportunity-canary-${seeds[0]}.safe.json
jobs=()
worker_status=$(sacct --allocations --noheader --parsable2 -j "$array" -o JobIDRaw,JobID,Account,State,ExitCode)
while IFS='|' read -r raw logical account state code; do
    if [[ $logical =~ ^${array}_([0-2])$ ]]; then
        index=${BASH_REMATCH[1]}
        [[ $raw =~ ^[1-9][0-9]*$ && $raw != "$canary_job" && $account == joel.harley && $state == COMPLETED && $code == 0:0 ]]
        [[ -z ${jobs[index]+defined} ]]
        jobs[index]=$raw
    fi
done <<< "$worker_status"
[[ ${#jobs[@]} == 3 && ${jobs[0]} != "${jobs[1]}" && ${jobs[0]} != "${jobs[2]}" && ${jobs[1]} != "${jobs[2]}" ]]
[[ $(sacct --allocations --noheader --parsable2 -j "$canary_job" -o JobIDRaw,JobID,Account,State,ExitCode) == \
    "$canary_job|$canary_job|uf-dsi|COMPLETED|0:0" ]]

runtime=/blue/uf-dsi/$USER
weight=$runtime/kam_hotpot_weight_observation_v1
export PYTHONPATH="$owner:$stage:$weight"
module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

want=("$canary")
for seed in "${seeds[@]}"; do want+=("joint-opportunity-$seed.private.json" "joint-opportunity-$seed.safe.json"); done
manifest_content=$(sha256sum "${want[@]}")
[[ $manifest_content == "$(cat JOINT_TAPES.sha256)" ]]
for file in "${want[@]}"; do [[ -O $file && -f $file && ! -L $file && $(stat -c %a "$file") == 600 ]]; done
read -r canary_sha _ < CANARY.sha256
fits=()
for i in "${!seeds[@]}"; do
    seed=${seeds[i]}
    private=joint-opportunity-$seed.private.json
    safe=joint-opportunity-$seed.safe.json
    read -r private_sha _ <<< "$(sha256sum "$private")"
    read -r safe_sha _ <<< "$(sha256sum "$safe")"
    fits+=(--fit "$seed" "$private" "$private_sha" "$safe" "$safe_sha" "${jobs[i]}")
done
out=joint-opportunity-pooled.safe.json
python -B "$owner/reduce_joint_opportunity.py" \
    --pooled "$owner/hotpot-weight-observation.safe.json" 29dd7a84e2724aa4c473ba95feaa9ce3e27f60a98acc1c9de070ac42fb20b34e \
    --canary "$canary" "$canary_sha" "$canary_job" "${fits[@]}" --out "$out"
sha256sum "$out"
