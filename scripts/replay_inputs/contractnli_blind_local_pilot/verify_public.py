"""Verify the aggregate of the blinded training-only language reviewer pilot."""
from hashlib import sha256
import json
from pathlib import Path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    scope = Path(__file__).resolve().parent
    repo = scope.parents[2]
    for name, pin in read(scope / 'manifest.json').items():
        assert digest(repo / name) == pin
    prepared = read(scope / 'aggregate-receipt.json')
    assert prepared['plan_sha256'] == digest(scope / 'plan.json')
    assert prepared['unique_selected_families'] == 8 and prepared['spans_per_reader'] == 24
    assert prepared['equal_display_token_width_within_each_selected_family_verified']
    assert prepared['selected_families_by_publisher_class'] == {'Entailment':4, 'Contradiction':4}
    assert prepared['publisher_development_or_test_members_opened'] == prepared['external_text_transfers'] == 0
    result = read(repo / 'results/general_benchmarks_evidence_loss/ld-contractnli-blind-semantic-local-pilot.json')
    assert result['plan_sha256'] == prepared['plan_sha256']
    assert result['preparation_sha256'] == digest(scope / 'aggregate-receipt.json')
    assert result['source_only_publisher_train'] and not result['human_experts_or_context_review_used']
    assert not result['native_notmentioned_or_model_performance_scored']
    groups = result['semantic_families']
    assert groups['overall']['all_conditions_for_local_family'] == 0
    assert groups['overall']['both_reviewers_witness_expected'] == 3
    assert groups['overall']['donors_both_irrelevant'] == 7
    assert groups['overall']['both_reviewers_both_donors_irrelevant'] == 1
    for key, value in groups['overall'].items():
        assert value == groups['Entailment'][key] + groups['Contradiction'][key]
    assert result['inter_review_votes'] == {'exact_agreement':19,'items':24}
    assert all(sum(values.values()) == 24 for values in result['per_reviewer_tag_histograms'].values())
    print('Verified the separate reviewed-source scope, counts, agreement and zero fully qualified families.')


if __name__ == '__main__':
    main()
