"""Verify the original-family contextual expansion from aggregate files alone."""
from hashlib import sha256
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
REPOSITORY = PACKAGE.parents[2]
PLAN_SHA = '3f3fee71ba56e9f720c00464461387602c2f8a1f696e50653acc794d49b1d601'
RECEIPT_SHA = '8596f753a701af2a9c32600df5f35b2566e5c3a40e2430818d00525783cfde7d'
DONOR_COLLISION = 'donor_overlap_with_publisher_annotation_evidence'


def checked(path, pin):
    value = path.read_bytes()
    assert sha256(value).hexdigest() == pin, path.name
    return value


def check_lane(row, added, symmetric, chosen):
    assert row['added_original_tokens'] == added and row['symmetric_padding'] == [added//2]*2
    assert row['split_probe_attempts'] == 8*(added+1)
    assert row['blocked_families'] == 1 and row['eligible_families_under_fixed_order'] == 7
    assert row['eligible_families_at_symmetric_padding'] == symmetric
    assert row['eligible_families_requiring_fixed_asymmetric_fallback'] == 7-symmetric
    assert row['eligible_families_by_publisher_class'] == {'Entailment':4, 'Contradiction':3}
    assert sum(row['symmetric_feasible_by_publisher_class'].values()) == symmetric
    assert row['number_of_hypotheses_with_both_original_matched_classes_feasible'] == 3
    assert {key: count for key,count in row['selected_geometry_frequency'].items() if count} == chosen
    for split in row['all_source_eligible_families_by_padding_option']:
        left, right = [int(x) for x in split.split('+')]
        assert left+right == added
    assert max(row['all_source_eligible_families_by_padding_option'].values()) == 5
    assert row['padding_options_feasible_simultaneously_across_all_8_families'] == 0
    assert row['failure_reasons_unavoidable_across_every_split_of_blocked_families'] == {DONOR_COLLISION:1}
    assert row['selected_expansions_retaining_original_minimum_witness_donor_gap_32'] == 7
    assert row['selected_witness_expansions_reaching_other_official_evidence_span_histogram'] == {'0':4, '1':3}


def verify():
    plan = json.loads(checked(PACKAGE/'plan.json', PLAN_SHA))
    output = REPOSITORY/'results/general_benchmarks_evidence_loss/ld-contractnli-matched-context-census.json'
    report = json.loads(checked(output, RECEIPT_SHA))
    checked(PACKAGE/'qualify_context.py', report['geometry_code_sha256'])
    assert report['plan_sha256'] == PLAN_SHA
    assert report['original_geometry_preparer_sha256'] == plan['original_geometry_preparer_sha256']
    assert report['original_total_source_families_recreated'] == 8 and report['original_unique_hypothesis_pairs'] == 4
    assert report['original_publisher_classes'] == plan['expected_original_publisher_class_counts']
    assert report['repeated_original_training_source_mechanism_only']
    assert not report['fits_the_original_4_by_4_matched_roster_at_16_token_expansion']
    assert not report['fits_the_original_4_by_4_matched_roster_at_8_token_sensitivity']
    assert not report['semantic_necessity_or_sufficiency_assessed']
    assert report['publisher_development_test_or_model_data_opened'] == report['previous_private_packets_votes_or_truth_opened'] == report['new_review_examples_or_packets_created'] == 0
    check_lane(report['primary'], 16, 3, {'0+16':2,'8+8':3,'16+0':2})
    check_lane(report['conditional_eight_token_sensitivity'], 8, 2, {'0+8':2,'4+4':2,'5+3':1,'8+0':2})
    print('Matched-context source geometry, conditional sensitivity, and sealed scope verified.')


if __name__=='__main__':
    verify()
