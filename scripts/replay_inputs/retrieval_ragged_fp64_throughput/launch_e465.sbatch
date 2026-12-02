#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
set -euo pipefail
umask 077
root=$1
device=$2
module load pytorch/2.8.0
python=$(command -v python)
pin=09d1bd30421851f5fbbd7ea688f834bf8ecf238d7d9bb0b59716f7c83190d7d1
gpu=
if test "$device" = cuda; then gpu='RTX PRO 6000'; fi
exec sh "$root/source/run_e465.sbatch" "$root/source" "$python" "$device" "$root/$device.safe.json" "$pin" "$gpu"
