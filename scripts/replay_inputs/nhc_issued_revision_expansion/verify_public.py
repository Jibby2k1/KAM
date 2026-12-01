"""Verify exact source scope, source/capture commitments and all registered floors."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).parent

def read(name):
    return json.loads((HERE/name).read_bytes())

def digest(name):
    return sha256((HERE/name).read_bytes()).hexdigest()

selection=read('selection-lock.json')
lock=read('execution-lock.json')
result=read('aggregate.json')
transport=read('transport-summary.json')
assert lock['origin_proposal_sha256']==selection['proposal_sha256']==digest('PROTOCOL.md')
assert selection['prior_parser_sha256']==lock['prior_parser_sha256']==digest('prior_parser.py')
assert lock['locked_before_any_advisory_request'] and lock['metadata_discrepancy_probe_did_not_change_plan']
assert result['scope_lock_sha256']==transport['scope_sha256']==digest('selection-lock.json')
for field,name in (('transport_sha256','fetch.py'),('metadata_sha256','metadata.py'),('outcome_parser_sha256','qualification.py'),('expanded_parser_sha256','expanded_parser.py')):
    assert lock[field]==digest(name)
assert lock['advisory_plan_sha256']==result['advisory_plan_sha256']==transport['advisory_plan_sha256']
assert lock['selected_storm_plan_sha256']==transport['storm_plan_sha256']
assert result['advisory_capture_sha256']==transport['phases']['advisory']['capture_sha256']
assert result['execution_lock_sha256']==digest('execution-lock.json')
assert [transport['phases'][name]['requests'] for name in ('season','storm','advisory')]==[12,142,276]
assert sum(row['body_bytes'] for row in transport['phases'].values())==11750244<16000000
assert result['verified_historical_first_web_arrival_blocks']==0 and result['no_readers_or_models'] and not result['earlier_pilot_overlap']
assert result['development_gate'] and result['test_source_gate'] and result['full_source_admission']
assert not result['reserve_fit_gate_if_training']
assert set(result['by_block'])=={f'{v["year"]}-{v["atcf_prefix"].lower()}' for v in selection['index_roster']}
blocks=result['by_block']
observed=[row['conservative']['capacity'] for row in blocks.values()]
assert observed==[2,0,1,1,5,2,3,4,2,3,5,3]
assert sum(row['typed_admission_counts']['eligible_pairs'] for row in blocks.values())==135
assert sum(row['typed_admission_counts']['changed'] for row in blocks.values())==85
assert sum(row['typed_admission_counts']['stable'] for row in blocks.values())==50
assert result['test_nonempty_block_count']==8 and result['test_total_credited_pairs']==27
assert digest('aggregate.json')=='e3721fd45b3de2f355fd15d1560fb39f7bc824cd9747eec6f52909ad4d7dc1f5'
assert {p.name for p in HERE.iterdir() if p.is_file()}=={'README.md','PROTOCOL.md','selection-lock.json','fetch.py','metadata.py',
 'prior_parser.py','expanded_parser.py','qualification.py','execution-lock.json','aggregate.json','transport-summary.json','verify_public.py'}
print('Fresh storm/season independence, exact locks, 8/27 held-out admission, and distinct fit-reserve miss verified.')
