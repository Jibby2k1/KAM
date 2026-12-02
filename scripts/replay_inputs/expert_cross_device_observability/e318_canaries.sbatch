#!/usr/bin/env bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:08:00
#SBATCH --job-name=kam-e318-profile-canary
set -euo pipefail
umask 077
bundle=$(cd "$1" && pwd)
root=$(cd "$2" && pwd)
device=$3
manifest=$4
cd "$bundle"
printf '%s  E318_STAGE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c E318_STAGE.sha256 --quiet
case "$device" in
    L4)
        initial_pin=d50bb3714639d6547b93368f0e6134281e10b07d31eb53bb3434044cdf40c77c
        source "$bundle/inherited/e306_env.sh" "$bundle/inherited" "$root" "$initial_pin"
        ;;
    RTX)
        initial_pin=e9c950cf5c25e427f41ff30598e15985b5811d0da8e3ffe006a72611a13d31ad
        source "$bundle/inherited/e310_env.sh" "$bundle/inherited" "$root" "$initial_pin"
        ;;
    *)
        printf 'Unknown device scope %s\n' "$device" >&2
        exit 2
        ;;
esac
runner="$bundle/run_e318.py"
python -B "$runner" --device "$device" --phase native-clean --canary --output "$root/native-canary"
native="$root/native-canary/terminal.json"
native_pin=$(sha256sum "$native" | cut -d ' ' -f 1)
python -B "$runner" --device "$device" --phase canary-clocks --canary --native-canary "$native" "$native_pin" --output "$root/clock-canary"
clock="$root/clock-canary/terminal.json"
clock_pin=$(sha256sum "$clock" | cut -d ' ' -f 1)
profile_args=(
    --device "$device"
    --phase profile
    --canary
    --native-canary "$native" "$native_pin"
    --clock-canary "$clock" "$clock_pin"
    --output "$root/profile-canary"
)
python -B "$runner" "${profile_args[@]}"
