#!/bin/bash
set -euo pipefail
umask 077
root=$SLURM_SUBMIT_DIR
source_root=/blue/uf-dsi/$USER/kam_maven_witness_seal_v1
llama=${1:?missing Llama job}
smol=${2:?missing Smol job}
llama_pin=${3:?missing Llama receipt}
smol_pin=${4:?missing Smol receipt}
[[ "$llama" =~ ^[0-9]+$ && "$smol" =~ ^[0-9]+$ && "$llama" != "$smol" ]]
[[ "$llama_pin" =~ ^[a-f0-9]{64}$ && "$smol_pin" =~ ^[a-f0-9]{64}$ && "$llama_pin" != "$smol_pin" ]]
manifest=9596dec134cd44cb5dc83c7be900d3b8dae54ec460c5310bf9f7a007172c8fd8
owner=9b4769e64776c2c2ee89afafd923d0b72708d2473a194149871ce2ed64167495
llama_preflight=b6c0a50ce5028ecea922f30078e8ef96c86a7a1ca7c4d428a8cf5df096361097
smol_preflight=15c66b48b5f09472f259ef884af29d8267ad46653742ccb737774aa1375ab200
prog_tar=ce1e50ee63cb823942ac434b14b3c1e821878cf1b37be9fb195ab28b8efadbd0
program=$root/program
llama_dir=$root/work-llama/review-$llama
smol_dir=$root/work-smol/review-$smol
report=$root/aggregate-$SLURM_JOB_ID.safe.json
sacct_file=$root/reviewer-sacct-$SLURM_JOB_ID.safe.txt
execution=$root/owner-execution-$SLURM_JOB_ID.safe.json
printf '%s  %s\n' "$prog_tar" "$root/program.tar" | sha256sum --check --status
(cd "$program" && sha256sum --check --status SHA256SUMS)
for source in "$source_root/run-1" "$source_root/run-2"; do
  printf '%s  %s\n' "$manifest" "$source/manifest.safe.json" "$owner" "$source/scorer/key.private.json" | sha256sum --check --status
done
printf '%s  %s\n' "$llama_pin" "$llama_dir/reviewer.safe.json" "$smol_pin" "$smol_dir/reviewer.safe.json" | sha256sum --check --status
sacct -X -n -P -j "$llama,$smol" -o JobIDRaw,JobID,Account,State,ExitCode,Elapsed,AllocTRES > "$sacct_file"
module load pytorch/2.8.0
source /blue/uf-dsi/$USER/venvs/kam/bin/activate
python -B - "$sacct_file" "$llama" "$llama_dir" "$llama_preflight" "$smol" "$smol_dir" "$smol_preflight" <<'PY'
import json
import pathlib
import sys

receipt_file, llama, llama_dir, llama_preflight, smol, smol_dir, smol_preflight = sys.argv[1:]
lines = [line.split('|') for line in pathlib.Path(receipt_file).read_text().splitlines() if line.strip()]
rows = {line[0]: line for line in lines}
if len(lines) != 2 or set(rows) != {llama, smol}:
    raise SystemExit('reviewer-scheduler-roster')
for name, job, directory, preflight, account in (
    ('llama', llama, llama_dir, llama_preflight, 'uf-dsi'),
    ('smol', smol, smol_dir, smol_preflight, 'joel.harley'),
):
    row = rows[job]
    if len(row) != 7 or row[1:5] != [job, account, 'COMPLETED', '0:0'] or 'gres/gpu=1' not in row[6].split(','):
        raise SystemExit('reviewer-scheduler-execution')
    payload = json.loads((pathlib.Path(directory) / 'reviewer.safe.json').read_bytes())
    if not (payload['reviewer'] == name and payload['reviewer_preflight_sha256'] == preflight
            and payload['runtime']['job'] == job and payload['runtime']['dtype'] == 'bfloat16'
            and payload['runtime']['attention'] == 'sdpa'):
        raise SystemExit('reviewer-job-commitment')
PY
python -B "$program/grade_reviewers.py" --packet-root "$source_root/run-1" \
  --manifest "$source_root/run-1/manifest.safe.json" --manifest-sha256 "$manifest" \
  --protocol "$program/WITNESS_PROTOCOL.md" --llama-review "$llama_dir" --llama-safe-sha256 "$llama_pin" \
  --smol-review "$smol_dir" --smol-safe-sha256 "$smol_pin" --output "$report"
python -B - "$report" "$sacct_file" "$execution" "$manifest" "$llama" "$llama_pin" "$smol" "$smol_pin" <<'PY'
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

report, sacct, execution = map(Path, sys.argv[1:4])
manifest, llama, llama_pin, smol, smol_pin = sys.argv[4:]
record = {
    'study': 'kam-maven-clause-witness-owner-execution-v1',
    'grader_job_id': os.environ['SLURM_JOB_ID'],
    'reviewer_job_ids': {'llama': llama, 'smol': smol},
    'reviewer_receipts_sha256': {'llama': llama_pin, 'smol': smol_pin},
    'reviewer_accounting_sha256': sha256(sacct.read_bytes()).hexdigest(),
    'packet_manifest_sha256': manifest,
    'two_source_replays_authenticated': True,
    'aggregate_sha256': sha256(report.read_bytes()).hexdigest(),
    'private_rows_exported': False,
}
encoded = (json.dumps(record, indent=2, sort_keys=True) + '\n').encode()
with execution.open('xb') as stream:
    stream.write(encoded)
print(sha256(encoded).hexdigest())
PY
