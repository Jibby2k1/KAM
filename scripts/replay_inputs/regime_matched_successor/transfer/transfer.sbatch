#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
module load pytorch/2.8.0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
domains=(ecb dubois keller)
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
"$python" -B -c 'import sys, torch; from pathlib import Path; from capture_dose import run; from fresh_capture import local; torch.set_num_threads(2); m=Path(sys.argv[1]); x=sys.argv[2]; d=torch.device("cuda"); local(Path("."), m, x, d); run(Path("."),m,x,d)' "${2:?}" "${domains[${SLURM_ARRAY_TASK_ID:?}]}"
