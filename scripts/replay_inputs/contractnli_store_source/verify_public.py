"""Verify the released training-only source geometry and scope."""
from hashlib import sha256
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    scope = Path(__file__).resolve().parent
    repo = scope.parents[2]
    for file, expected in read(scope / 'manifest.json').items():
        assert digest(repo / file) == expected
    original_lock = read(scope / 'lock.json')
    acquisition = read(scope / 'acquisition-receipt.json')
    assert original_lock['train_member_sha256'] == acquisition['train_sha256']
    assert acquisition['content_length'] == 65_362_913 and not acquisition['test_dev_or_original_document_members_transferred']
    assert acquisition['central_directory_transfer_bytes'] + acquisition['train_range_transfer_bytes'] == 1_798_287
    output_dir = repo / 'results/general_benchmarks_evidence_loss'
    original = read(output_dir / 'ld-contractnli-store-source-geometry.json')
    bounded = read(output_dir / 'ld-contractnli-complete-donor-source.json')
    assert original['lock_sha256'] == digest(scope / 'lock.json')
    assert bounded['lock_sha256'] == digest(scope / 'bounded-lock.json')
    assert not original['fit_or_evaluate_models'] and not original['donor_semantic_irrelevance_adjudicated']
    assert bounded['source_geometry_only'] and not bounded['held_out_or_model_outcomes_read']
    assert not bounded['semantic_donor_irrelevance_labels_generated']
    assert original['counts']['publisher_train_document_count'] == 423
    assert original['template_family_coalescing']['families'] == 414
    primary = original['counts']['family_capacity']
    assert primary['sliding_window_any'] == 358
    assert primary['whole_source_span_any'] == bounded['cells']['0']['any_groups'] == 34
    for row in bounded['cells'].values():
        assert row['any_groups'] == row['entailment_groups'] + row['contradiction_groups'] - row['overlap']
        assert row['max_balanced_per_label'] == min(row['entailment_groups'], row['contradiction_groups'],
                                                   row['any_groups'] // 2)
    assert bounded['cells']['8']['any_groups'] == 292 and bounded['cells']['8']['max_balanced_per_label'] == 128
    assert bounded['minimum_geometry_gate_28_per_label_passed']
    print('Verified publisher training format, bounded extraction, and donor geometry without raw records.')


if __name__ == '__main__':
    main()
