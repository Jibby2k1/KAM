"""Verify the exact published O05 source receipt without catalog or model data."""
from hashlib import sha256
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
RESULT = BASE.parents[2] / 'results/general_benchmarks_evidence_loss'
RECEIPT = '73f07996fc4d7087c4ca3a403341cd1120c4a7c1f14b0797874f818ef17b9df4'
PLAN = 'e1c48d153f6be1b340996e803d501ccd960826bde75dacc6b3a844cb35366dc7'
SID = 'd586f601ce1d431a2031d78a9dd948f1b3217d4247fd1b568a18972db961f634'


def check(path, expected):
    data = path.read_bytes()
    assert sha256(data).hexdigest() == expected, path.name
    return data


def read(path, expected):
    return json.loads(check(path, expected))


def verify():
    plan = read(BASE/'plan.json', PLAN)
    receipt = read(RESULT/'ld-debian-bookworm-o05-source.json', RECEIPT)
    metadata = read(RESULT/'ld-debian-bookworm-release-preflight.json', receipt['authority_receipt_sha256'])
    sid = read(BASE/'cached-sid-projection-verification.json', SID)
    ledger = read(BASE/'transfer-ledger.json', receipt['download_commitment_sha256'])
    check(BASE/'archive/run.py', receipt['audit_code_sha256'])
    check(BASE/'archive/fetch_bookworm.py', receipt['fetch_code_sha256'])
    check(BASE/'archive/validate_cached_sid.py', sid['verifier_code_sha256'])
    check(BASE/'archive/prior_roles_run.py', plan['signed_cache_pins']['prior_six_edge_roles_source'])
    assert plan['readiness'] == receipt['prospective_readiness_minimums']
    assert receipt['plan_sha256'] == ledger['plan_sha256'] == sid['plan_sha256'] == PLAN
    assert metadata['signed_metadata_identity_passed']
    assert receipt['fixed_effective_archive_endpoints'] == plan['fixed_effective_archive_endpoints']
    assert all(row['indexes'] == plan['index_content_pins'] for row in metadata['authenticated_bookworm_release_pins'])
    assert ledger['verified_index_objects'] == receipt['verified_bookworm_indexes'] == plan['index_content_pins']
    assert len(sid['projections']) == 4 and all(row['projection_content_equal'] for row in sid['projections'])
    assert sid['additional_download_bytes'] == 0 and sid['no_model_inputs_or_oracle_rows_assembled']
    calls = ledger['actual_requests']
    assert len(calls) == 4 and sorted(row['method'] for row in calls) == ['GET','GET','HEAD','HEAD']
    bodies = sum(row['body_bytes'] for row in calls)
    transfer = sum(row['body_bytes'] + row['header_bytes'] for row in calls)
    assert sum(row['bytes'] for row in plan['index_content_pins'].values()) == bodies == 18_287_080
    assert transfer == receipt['http_response_header_and_body_bytes'] == 18_290_453
    assert transfer == ledger['http_response_header_and_body_bytes'] <= ledger['hard_http_response_header_and_body_cap_bytes']
    for role in (receipt['role_capacity_after_fit_development_exclusion_only'],
                 receipt['role_capacity_after_fit_development_and_retained_o01_o07_witness_exclusion']):
        optimum = min(role['allowable_target_families'], role['allowable_genuine_sham_families'] // 2)
        assert role['exact_group_disjoint_target_sham_case_capacity'] == optimum
        assert role['distinct_role_families_in_deterministic_witness'] == 2 * optimum
    main = receipt['role_capacity_after_fit_development_and_retained_o01_o07_witness_exclusion']
    bank = receipt['stable_auxiliary_inventory']
    allowed = bank['allowable_stable_sid_families'] + bank['allowable_stable_bookworm_families'] - bank['allowable_stable_families_in_both_codenames']
    assert allowed == bank['allowable_distinct_stable_families_either_codename'] == 878
    assert main['exact_group_disjoint_target_sham_case_capacity'] == 232
    assert 232 >= plan['readiness']['minimum_role_disjoint_cases']
    assert 878 >= plan['readiness']['minimum_stable_background_families']
    assert all(receipt['early_source_gate_components'].values()) and receipt['o05_early_source_gate_passed']
    assert receipt['source_only'] and receipt['model_input_or_oracle_rows_assembled'] == 0
    assert not receipt['six_block_qualification_tested'] and receipt['additional_sid_or_later_index_bytes'] == 0
    print('The locked Bookworm O05 aggregate and audit sources verified without raw inputs.')


if __name__ == '__main__':
    verify()
