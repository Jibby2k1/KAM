"""Verify a count-only lexical diagnostic and its private-boundary commitments."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULT = HERE.parents[2] / 'results/general_benchmarks_evidence_loss/ld13-mathlib-lexical-diagnostic.json'
PIN = '7010ab3f1ea9e05d774e97e3d05e4219f6c716bc68dd703211d153c81a1c0c54'
REPLAY_PIN = 'f813b770223d143b3c54a36d47873c256aef84a9887d0c2b700e04de8ed57912'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def verify():
    assert digest(RESULT) == PIN
    assert digest(HERE / 'independent-replay.json') == REPLAY_PIN
    r = load(RESULT)
    plan = load(HERE / 'protocol.json')
    seal = load(HERE / 'blind-score-seal.json')
    opened = load(HERE / 'proof-label-open-marker.json')
    replay = load(HERE / 'independent-replay.json')
    assert all(f['protocol_sha256'] == digest(HERE / 'protocol.json') for f in (r, seal, opened, replay))
    assert r['blind_score_seal_sha256'] == opened['blind_score_seal_sha256'] == digest(HERE / 'blind-score-seal.json')
    assert opened['stage'] == 'before-open-proof-use-label-sidecar'
    assert r['proof_label_open_marker_sha256'] == digest(HERE / 'proof-label-open-marker.json')
    assert seal['score_generator_sha256'] == digest(HERE / 'produce.py')
    assert seal['evaluator_sha256'] == digest(HERE / 'evaluate.py')
    assert seal['visible_statement_rows_sha256'] == plan['source_rows_sha256']
    assert r['private_label_sidecar_sha256'] == plan['private_label_sidecar_sha256']
    assert r['pinned_transport_aggregate_sha256'] == plan['statement_transport_aggregate_sha256']
    assert seal['proof_label_records_read_by_producer'] == r['learned_models_fit'] == r['row_outputs_or_label_ids_in_public_aggregate'] == 0
    assert r['conditional_two_file_diagnostic_only'] and not r['independent_generalization_inference_claimed']
    assert replay['aggregate_sha256'] == PIN
    assert replay['private_scores_byte_identical_on_new_producer_process']
    assert replay['all_neutral_exact_metric_aggregates_matched']
    assert r['all_toy_exhaustive_tie_cases_exact'] == 324 and r['exact_rotation_chance_validation_cases'] == 8
    assert seal['banks'] == r['all_eight_rotations_checked_for_each_bank'] == 19
    expected = {'Filter/all':14,'Filter/unique':13,'Matrix/all':5,'Matrix/unique':5,'pooled/all':19,'pooled/unique':18}
    chance = tuple(Fraction(r['expected_uniform_chance'][m]['exact_fraction']) for m in ('top1','top3','mrr'))
    assert chance == (Fraction(1,8),Fraction(3,8),Fraction(761,2240))
    for key, counts in r['scope_aggregates'].items():
        assert counts['banks'] == expected[key]
        for method,metrics in counts['metrics'].items():
            result = []
            for name in ('top1','top3','mrr'):
                v = Fraction(metrics[name]['exact_fraction'])
                assert 0 <= v <= 1 and float(v) == metrics[name]['decimal']
                result.append(v)
            if method in ('fixed_slot','hash_rotation'):
                assert tuple(result) == chance
    pooled = r['scope_aggregates']['pooled/all']['metrics']
    for stat, wanted in ('top1','10/19'), ('top3','15/19'):
        assert pooled['bm25'][stat]['exact_fraction'] == pooled['char_ngram'][stat]['exact_fraction'] == wanted
    assert pooled['bm25']['mrr']['exact_fraction'] == '4469/6384'
    assert pooled['char_ngram']['mrr']['exact_fraction'] == '1499/2280'
    print('Verified the blind-score seal, exact chance, and all six file/sensitivity summaries.')


if __name__ == '__main__':
    verify()
