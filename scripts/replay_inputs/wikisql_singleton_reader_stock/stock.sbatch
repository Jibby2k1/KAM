#!/bin/bash
#SBATCH --job-name=wikisql-stock
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# == 2 && "$1" =~ ^[a-f0-9]{64}$ && "$2" =~ ^[a-f0-9]{64}$ ]]
stage_pin=$1
role_pin=$2
index=$SLURM_ARRAY_TASK_ID
[[ "$index" =~ ^[012]$ && "$SLURM_JOB_PARTITION" == hpg-rtx6000 && "$SLURM_JOB_ACCOUNT" != bala1s ]]

base=/blue/uf-dsi/$USER
stage=$SLURM_SUBMIT_DIR
source=$base/kam_wikisql_singleton_reader_stock_blind_v1
result=$base/kam_wikisql_singleton_reader_stock_results_v1
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
protocol=e1c34ebddfe19f92418b6aa3ec057baed3b74ddd77dacfd7a555eb90825dae98

[[ "$stage" == "$base/kam_wikisql_singleton_reader_stock_stage_v1" ]]
for dir in "$stage" "$source" "$result"; do
  [[ -d "$dir" && ! -L "$dir" && -O "$dir" && $(stat -c %a "$dir") = 700 ]]
done
cd "$stage"
printf '%s  %s\n' "$stage_pin" SOURCE.sha256 "$protocol" PROTOCOL.md "$role_pin" "$source/role.safe.json" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
wire="$source/shard-$index.json"
[[ -f "$wire" && ! -L "$wire" && -O "$wire" && $(stat -c %a "$wire") = 600 ]]
wire_pin=$(/usr/bin/python3 - "$source/role.safe.json" "$index" "$protocol" <<'PY'
import json, re, sys
from pathlib import Path
p = Path(sys.argv[1])
index = int(sys.argv[2])
role = json.loads(p.read_bytes())
if (role["study"] != "kam-wikisql-singleton-stock-engineering-seal-v1" or role["protocol_sha256"] != sys.argv[3]
        or role["geometry_receipt_sha256"] != "197a7d85e183c18e8aa581c4558fd2a918007ba09e275e09f3f223768fc96f78"):
    raise SystemExit("Unexpected role authority")
by_index = {row["shard_index"]: row for row in role["shards"]}
row = by_index[index]
if (len(role["shards"]) != 3 or set(by_index) != {0, 1, 2}
        or row["filename"] != f"shard-{index}.json" or row["components"] != 8 or row["views"] != 96
        or not re.fullmatch("[0-9a-f]{64}", row["sha256"]) or (p.parent / row["filename"]).stat().st_size != row["bytes"]):
    raise SystemExit("Unexpected blind shard manifest")
print(row["sha256"])
PY
)
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B "$stage/run_stock.py" --wire "$wire" --wire-sha256 "$wire_pin" \
    --protocol "$stage/PROTOCOL.md" --protocol-sha256 "$protocol" --model-root "$model" \
    --shard-index "$index" --output-dir "$result/shard-$index"
(cd "$result/shard-$index" && sha256sum stock-worker.safe.json)
