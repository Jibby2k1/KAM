#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e174-live-index
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:03:00
set -euo pipefail
umask 077
cd "$1"
sha256sum -c SHA256SUMS
work="run-${SLURM_JOB_ID:?}"
mkdir "$work"
export LC_ALL=C
uname -m > "$work/device.txt"
lscpu | awk -F: '$1=="Model name" {gsub(/^ +/,"",$2); print $2; exit}' >> "$work/device.txt"
g++ --version | head -1 > "$work/compiler.txt"
g++ -std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror index_bench.cpp -o "$work/index_bench"
srun --ntasks=1 --cpu-bind=cores "$work/index_bench" --fixture > "$work/fixture.txt"
srun --ntasks=1 --cpu-bind=cores "$work/index_bench" > "$work/timing-x86.csv"
(cd "$work"; sha256sum device.txt compiler.txt fixture.txt timing-x86.csv > results-sha256.txt)
