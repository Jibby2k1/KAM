#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
python=${1:-python3}
archive="$here/source-stage.tar.gz"
printf '%s  %s\n' b9e4ab8c6c0608a51bd1b1da325e1a1df5cd7ce42eaec107a744fdd0329e1f6b "$archive" | shasum -a 256 -c
umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-e318.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
tar -xzf "$archive" -C "$scratch"
work="$scratch/stage-v1"
cd "$work"
printf '%s  E318_STAGE.sha256\n' 980dd9e4c05cb1bdbba6b596b8b4e3dcf90def0e3b4593ab9458d6c3f98a3867 | shasum -a 256 -c
shasum -a 256 -c E318_STAGE.sha256 >/dev/null
r="$here/receipts"
args=(
  --native-canary L4 "$r/l4-canary-v2/native-canary/terminal.json" 9d10e9ca2299505809c618b911e85105509f4e770d33467a3f8c7a0d7f762778
  --native-canary RTX "$r/rtx-canary-v2/native-canary/terminal.json" e60296a552ee68ff42001d4186465900bc15b8d09acd248a64e4efbac452ef36
  --native-seed L4 0 "$r/l4-clean-v1/native-0/terminal.json" d45e8b57f6be0e65e9d6e16ae16c9b522c0c3db0b954dcc92a49611c13fc0847
  --native-seed L4 1 "$r/l4-clean-v1/native-1/terminal.json" e8455e7fc7f2aca4473ff6849a95b6bc47e355d1dfbafdc0a9a2a0889abf3dea
  --native-seed RTX 0 "$r/rtx-clean-v1/native-0/terminal.json" 0986cd2cbf2759394bd3e19a8482a7843b3a17e9745cfd05b7970551b8af75b5
  --native-seed RTX 1 "$r/rtx-clean-v1/native-1/terminal.json" da49350c2035184c9c5e40ac86c80253ac4cc6dac4c954e6b9a6e6fd366a48e2
  --output "$scratch/aggregate.json"
)
PYTHONPATH="$work" "$python" -B collect_e318.py "${args[@]}"
cmp "$scratch/aggregate.json" "$here/aggregate.json"
printf '%s  %s\n' 78904de28708fc4309f461d3b968395342ba8d206d9fe1426f93b44c9b60a44b "$here/aggregate.json" | shasum -a 256 -c
"$python" -B - "$r" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
for device, digest in {
    'l4': 'b7fbcd128baaf101e8293dfec4bed0975c19f05d60cb6d432c45d1bfbb299bb7',
    'rtx': '3f5dbeceb3e56ef71b231de41914c867139e1c2db872ddcf0f85f167f0167545',
}.items():
    path = root / f'{device}-canary-v2/profile-canary'
    terminal = (path / 'terminal.json').read_bytes()
    aggregate = (path / 'aggregate.json').read_bytes()
    assert hashlib.sha256(terminal).hexdigest() == digest
    assert hashlib.sha256(aggregate).hexdigest() == json.loads(terminal)['aggregate_sha256']
    row = json.loads(aggregate)
    assert row['status'] == 'profile-canary-scope-withheld' and row['raw_trace_exported'] is False
    probe = row['generated_repeated_name_device_probe']['activity']
    assert probe['scope_linked_kernel_counts'] == [2] * 8
    assert probe['scope_graph_node_ids_present_counts'] == probe['scope_linked_staging_copy_counts'] == [0] * 8
    assert not probe['repeated_name_fixture_site_identity']
    assert all(not v['decision']['paired_duration_attribution_eligible'] for v in row['widths'].values())
print('Original clean clocks reproduce exactly. Both NVIDIA profiling scope stops verify.')
PY
