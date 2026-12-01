"""Check both aggregate decisions and bounded public capture commitments."""
import json
from pathlib import Path
from hashlib import sha256

HERE=Path(__file__).parent

def load(name):
    return json.loads((HERE/name).read_bytes())

def sha(name):
    return sha256((HERE/name).read_bytes()).hexdigest()

base, corrected=load('aggregate.json'), load('repaired-aggregate.json')
transport=load('transport-summary.json')['phases']
lock, repair=load('execution-lock.json'), load('format-repair-lock.json')
flag=load('selection-lock.json')
assert flag['scout_sha256']==sha('SCOUT.md')
assert all(x['scope_lock_sha256']==sha('selection-lock.json') and x['execution_lock_sha256']==sha('execution-lock.json') for x in (base,corrected))
assert lock['lock_before_any_advisory_body_request'] and lock['parser_sha256']==sha('qualify.py')
assert lock['transport_sha256']==sha('fetch.py') and lock['metadata_code_sha256']==sha('metadata.py')
assert repair['repaired_parser_sha256']==sha('qualify_token_format_repair.py')
assert corrected['format_repair_lock_sha256']==sha('format-repair-lock.json')
assert corrected['original_unaltered_parser_result_sha256']==repair['original_aggregate_sha256']==sha('aggregate.json')
assert corrected['advisory_plan_sha256']==base['advisory_plan_sha256']==lock['advisory_plan_sha256']==repair['frozen_advisory_plan_sha256']
assert corrected['advisory_receipt_sha256']==base['advisory_receipt_sha256']==transport['advisory']['commitment_sha256']==repair['frozen_advisory_capture_sha256']
assert [transport[x]['requests'] for x in ('season','storm','advisory')]==[4,24,46]
assert all(set(t['status_counts'])=={'ok'} for t in transport.values())
assert sum(x['body_bytes'] for x in transport.values())==2068998<flag['acquisition']['maximum_all_response_bytes']
assert base['blocks_passing']==2 and not base['source_gate_passed']
assert corrected['blocks_passing']==corrected['required_blocks']==3 and corrected['source_gate_passed']
assert all(x['model_or_reader_runs']==x['verified_historical_web_first_arrival_blocks']==0 for x in (base,corrected))
expected=[(6,0,6,0),(4,3,1,1),(5,3,2,2),(6,4,2,2)]
for block, row in zip(sorted(corrected['blocks']),expected,strict=True):
    got=corrected['blocks'][block]
    assert got['typed_storms']==row[0] and got['source_counts']['changed']==row[1] and got['source_counts']['stable']==row[2]
    assert got['conservative_pair_capacity']==got['raw_nonreused_pair_capacity']==row[3]
print('Exact shared source commitments, independently corrected format, unchanged scope, and count-only decision verified.')
