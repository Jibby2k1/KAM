#!/usr/bin/env bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:09:00
#SBATCH --job-name=kam-e318-clean-clock
#SBATCH --array=0-1%2
set -euo pipefail
umask 077
bundle=$(cd "$1" && pwd)
result_root=$(cd "$2" && pwd)
device=$3
manifest=$4
native=$5
native_pin=$6
slot=${SLURM_ARRAY_TASK_ID:?}
cd "$bundle"
printf '%s  E318_STAGE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c E318_STAGE.sha256 --quiet
case "$device" in
    L4)
        inherited_pin=d50bb3714639d6547b93368f0e6134281e10b07d31eb53bb3434044cdf40c77c
        source "$bundle/inherited/e306_env.sh" "$bundle/inherited" "$result_root" "$inherited_pin"
        ;;
    RTX)
        inherited_pin=e9c950cf5c25e427f41ff30598e15985b5811d0da8e3ffe006a72611a13d31ad
        source "$bundle/inherited/e310_env.sh" "$bundle/inherited" "$result_root" "$inherited_pin"
        ;;
    *)
        printf 'Unknown device scope %s\n' "$device" >&2
        exit 2
        ;;
esac
args=(
    --device "$device"
    --phase native-clean
    --slot "$slot"
    --native-canary "$native" "$native_pin"
    --output "$result_root/native-$slot"
)
python -B "$bundle/run_e318.py" "${args[@]}"
