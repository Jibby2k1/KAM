"""Verify the two exact incremental candidate-build comparisons and timing gate."""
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
    publication = read(scope / 'publication-manifest.json')
    for file, sig in publication['sha256'].items():
        assert digest(repo / file) == sig
    lock_path = scope / 'lock.json'
    lock = read(lock_path)
    sources = {key: scope / key for key in ('protocol.json','replay.py','fixture-receipt.json','shape-estimate.json')}
    sources['dense_scout.py'] = scope.parent / 'debian_gtr_dense_scout/dense_scout.py'
    sources['scout-source.py'] = scope.parent / 'debian_development_lexical_scout/scout-source.py'
    assert {name: digest(path) for name, path in sources.items()} == lock['source_sha256']
    fixture = read(scope / 'fixture-receipt.json')
    assert fixture['runner_sha256'] == publication['fixture_original_source_sha256']
    assert fixture['protocol_sha256'] == digest(scope / 'fixture-protocol.json')
    assert fixture['fully_exact_same_shape'] and not fixture['labels_opened'] and len(fixture['cells']) == 8
    for cell in fixture['cells'].values():
        assert all(value['unequal_rows'] == 0 for arm, value in cell.items() if arm != 'eight_extra_padding_positions')
    output = read(repo / 'results/general_benchmarks_evidence_loss/ld-debian-gtr-exact-incremental-metal.json')
    assert output['registered_lock_sha256'] == digest(lock_path)
    assert not output['target_answers_labels_or_evaluation_data_read']
    assert [row['order'] for row in output['compared_pairs']] == [['reference','reuse'],['reuse','reference']]
    for row in output['compared_pairs']:
        assert row['bitwise'] == {'candidate_vectors_checked':37443, 'changed_vectors':0, 'changed_elements':0,
                                 'max_embedding_drift':0.0}
        assert row['ordered_rank_rows_checked'] == 760 and row['ordered_rank_differences'] == {'dense':0, 'hybrid':0}
        assert row['work']['prior_rows_reused'] + row['work']['rows_reevaluated'] == 37443
        assert row['work']['reference_padded_positions'] == 1905091 and row['work']['padded_positions'] == 1091779
        assert row['work']['cached_vector_file_bytes'] == 114450560
        clocks = row['candidate_build_ms']
        expected = (clocks['reference'] - clocks['reuse']) / clocks['reference']
        assert row['fractional_wall_savings'] == expected and expected >= .2
    assert output['passes_exact_fidelity_and_speed']
    print('Verified two paired cold-rebuild comparisons, exact rankings and the incremental speed gate.')


if __name__ == '__main__':
    main()
