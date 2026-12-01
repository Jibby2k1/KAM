"""Verify exact Mathlib source bank capacities from count-only artifacts."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULT = REPO / 'results/general_benchmarks_evidence_loss/ld13-mathlib-premise-exact-assembly.json'
RESULT_PIN = 'cc3ccddbf7a9cf38f6dcd2f2d73aa710c96035d616c5bf19cdae5a547af02164'


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def verify():
    assert pin(RESULT) == RESULT_PIN
    lock = load(HERE / 'protocol.json')
    capture = load(HERE / 'capture-receipt.json')
    audit = load(RESULT)
    replay = load(HERE / 'independent-replay.json')
    assert all(r['protocol_sha256'] == pin(HERE / 'protocol.json') for r in (capture, audit, replay))
    assert audit['capture_receipt_sha256'] == pin(HERE / 'capture-receipt.json')
    assert audit['assemble_source_sha256'] == pin(HERE / 'assemble.py')
    assert capture['capture_script_sha256'] == pin(HERE / 'capture.py')
    assert capture == audit['capture']
    assert replay['historical_aggregate_sha256'] == RESULT_PIN
    assert replay['exact_row_projection_sha256'] == capture['exact_private_projection_sha256']
    assert capture['same_module_source_and_cache_pins_verified'] and capture['generated_canary_checks_passed'] == 3
    assert replay['replayed_all_non_timing_fields_and_exact_bank_commitments'] and replay['all_projection_rows_byte_identical']
    assert audit['generated_optimizer_matches_exhaustive_cases'] == 4
    assert audit['scipy_version'] == lock['solver']['scipy_version']
    assert lock['primary_candidate_quota_including_one_positive'] == 8
    assert lock['separate_candidate_quota_sensitivity'] == 16
    totals = [0, 0, 0]
    expected = {
        'order-filters': (259, 67, 15, 14, 6),
        'matrix-determinants': (78, 23, 6, 5, 1),
        'multiplicative-subgroups': (89, 9, 2, 2, 0),
    }
    quotas = ('quota_8', 'quota_8_dependency_unique', 'quota_16')
    actual_sources = set()
    for row in lock['modules']:
        family = audit['source_family_capacity'][row['family']]
        assert family['origin_module'] == row['module'] and family['namespace'] == row['namespace']
        assert row['module'] not in actual_sources and row['module'] not in lock['prior_home_module_exclusions']
        actual_sources.add(row['module'])
        assert row['role'] == 'source-qualification-only'
        actual = (family['ordered_no_sorry_declarations'], family['quota_8']['qualified_targets'],
                  *(family[q]['exact_capacity'] for q in quotas))
        assert actual == expected[row['family']]
        assert family['at_least_three_exact_quota_8_banks'] == (actual[2] >= 3)
        assert family['sorry_axiom_exclusions'] == family['all_qualified_prior_family_proof_references'] == 0
        totals[0] += family['public_exported_theorems']
        totals[1] += family['ordered_no_sorry_declarations']
        totals[2] += family['quota_8']['exact_capacity']
        for q in quotas:
            item = family[q]
            assert item['exact_capacity'] == item['integer_upper_bound'] == item['feasible_capacity']
    assert totals == [448, 426, 23]
    assert totals[0] == capture['proof_row_count_total'] and totals[2] == audit['total_ordinary_exact_quota_8_banks']
    assert audit['joint_quota_8_dependency_unique']['exact_capacity'] == 21
    assert sorted(count['shared_direct_proof_theorem_identities_mathematical_library_only']
                  for count in audit['cross_family_dependency_counts'].values()) == [5, 6, 8]
    assert all(count['a_directly_references_number_of_b_home_declarations'] ==
               count['b_directly_references_number_of_a_home_declarations'] == 0
               for count in audit['cross_family_dependency_counts'].values())
    assert not audit['primary_source_floor_passed']
    assert replay['exact_capacity_cells'] == 10
    assert audit['prior_module_rows_used'] == audit['target_statements_or_proof_terms_exported'] == audit['model_scores_or_eval_cases_constructed'] == 0
    print('Verified all 10 exact bank counts, the family floor miss, and the independent replay.')


if __name__ == '__main__':
    verify()
