"""Verify the public aggregate, stage receipts, and signed point estimates."""
import argparse
from hashlib import sha256
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def verify(result_path):
    p, pre, m, lock, s, o, v = (load(HERE / file) for file in (
        'protocol.json', 'preflight.json', 'frozen-manifest.json', 'score-source-lock.json',
        'seal.json', 'final-open.json', 'replay.json'))
    r = load(result_path)
    pin = digest(HERE / 'protocol.json')
    assert all(file['plan_sha256'] == pin for file in (pre, m, lock, s, o, r, v))
    assert digest(result_path) == v['aggregate_sha256']
    assert all(digest(REPO / path) == value for path, value in p['public_sources'].items())
    trainer = digest(HERE / 'repetition_fit.py')
    scorer = digest(HERE / 'repetition_score.py')
    assert pre['trainer_sha256'] == m['trainer_sha256'] == s['trainer_sha256'] == trainer
    assert lock['score_sha256'] == s['score_sha256'] == v['source_sha256'] == scorer
    assert lock['development_or_final_outcomes_read'] == 0 and pre['passed']
    assert m['preflight_sha256'] == digest(HERE / 'preflight.json')
    assert s['score_source_lock_sha256'] == digest(HERE / 'score-source-lock.json')
    assert s['frozen_manifest_sha256'] == r['frozen_manifest_sha256'] == digest(HERE / 'frozen-manifest.json')
    assert v['seal_sha256'] == r['seal_sha256'] == o['seal_before_final_sha256'] == digest(HERE / 'seal.json')
    assert r['final_open_sha256'] == digest(HERE / 'final-open.json')
    assert o['stage'] == 'before_materializing_final_group_rows_and_targets'
    assert m['unordered_roster_sha256']['final'] == o['final_unordered_group_id_commitment'] == s['final_unordered_group_id_commitment']
    assert not s['final_inputs_targets_or_results_materialized'] and not m['final_inputs_or_targets_materialized']
    assert s['no_validation_selection_or_fourier'] and s['scored_ages'] == p['scored_ages']
    assert m['prior_eval_memberships_excluded'] + m['fresh_eval_roster_candidate_count'] == p['prime'] * (p['prime'] + 1) // 2
    assert m['fresh_eval_roster_candidate_count'] >= p['development_groups'] + p['final_groups']

    seeds, modes, arms, ages = (p[key] for key in ('paired_seeds', 'repetition_modes', 'paired_arms', 'scored_ages'))
    spans = len(seeds) * p['batch_size'] * p['maximum_total_steps']
    assert v['exact_paired_label_orientation_event_checks'] == spans
    assert v['prior_outcomes_opened'] == r['previous_checkpoints_outcomes_or_case_rows_opened'] == 0
    files, checkpoints, keys = {}, {}, set()
    endpoints = r['aggregate_by_fit_mode_arm_age']
    for seed, mode, arm in product(seeds, modes, arms):
        name = f'{seed}-{mode}-{arm}'
        path = HERE / 'fit-receipts' / f'fit-{name}.json'
        fit = load(path)
        files[path.name] = digest(path)
        assert (fit['seed'], fit['mode'], fit['arm']) == (seed, mode, arm)
        assert fit['plan_sha256'] == pin and fit['frozen_manifest_sha256'] == s['frozen_manifest_sha256']
        assert fit['parameter_count'] == m['architecture_trainable_parameters'][arm]
        assert fit['steps'] == p['maximum_total_steps'] and not fit['final_inputs_or_targets_materialized']
        assert set(map(int, fit['fit_and_development_ages'])) == set(p['validation_ages'])
        planned = m['schedule_by_seed'][str(seed)]
        assert set(map(int, planned['scored_ages'])) == set(ages)
        assert planned['fit_roster_sha256'] == m['unordered_roster_sha256']['fit']
        assert fit['order_sha256'] == planned['order_sha256'][mode]
        assert fit['labels_sha256'] == planned['labels_sha256'] and fit['orientation_sha256'] == planned['orientation_sha256']
        for age in ages:
            key = f'{seed}/{mode}/{arm}/{age}'
            raw = endpoints[key]
            assert raw['total_groups'] == p['final_groups'] == r['common_final_unordered_groups']
            assert 0 <= raw['strict_group_correct'] <= raw['total_groups'] and isfinite(raw['nll_nats'])
            keys.add(key)
            checkpoints[f'checkpoint-{name}-{age}.pt'] = fit['checkpoints'][str(age)]
            exposure = planned['scored_ages'][str(age)]
            assert exposure['events'] == p['batch_size'] * age
            assert .08 <= exposure['replaced_fraction'] <= .12
            assert .24 <= exposure['rare_retention_fraction_after_shared_first_cycle'] <= .26
            assert exposure['skewed_rare_ordered_row_exposures_range'][0] >= 1
    assert files == s['fit_receipt_sha256_by_name'] and checkpoints == s['checkpoint_sha256_by_name']
    assert len(files) == r['scored_fits'] == 12
    assert keys == set(endpoints) and len(keys) == v['scored_endpoints_with_independent_group_reduction'] == r['scored_endpoints'] == 24

    def check(key, series, unit):
        effect = r['paired_contrasts'][key][unit]
        same = lambda a, b: isclose(a, b, rel_tol=0, abs_tol=1e-12)
        assert len(effect['by_fit_seed']) == len(series)
        assert all(same(x, y) for x, y in zip(effect['by_fit_seed'], series))
        assert same(effect['mean'], mean(series))
        assert effect['positive_fit_seeds'] == sum(x > 0 for x in series)
        lo, hi = effect['crossed_seed_and_shared_group_95_percentile_interval']
        assert isfinite(lo) and isfinite(hi) and lo <= hi

    for unit, metric, scale in (('percentage_points', 'strict_group_correct', 100 / p['final_groups']),
                                ('nats', 'nll_nats', 1)):
        def cell(seed, mode, arm, age):
            return endpoints[f'{seed}/{mode}/{arm}/{age}'][metric] * scale
        for arm in arms:
            for age in ages:
                check(f'skew_minus_balanced/{arm}/{age}',
                      [cell(seed, 'skewed', arm, age) - cell(seed, 'balanced', arm, age) for seed in seeds], unit)
            for mode in modes:
                check(f'late_minus_early/{arm}/{mode}',
                      [cell(seed, mode, arm, ages[1]) - cell(seed, mode, arm, ages[0]) for seed in seeds], unit)
            check(f'mode_by_age/{arm}', [
                (cell(seed, 'skewed', arm, ages[1]) - cell(seed, 'balanced', arm, ages[1]))
                - (cell(seed, 'skewed', arm, ages[0]) - cell(seed, 'balanced', arm, ages[0])) for seed in seeds], unit)
        for age in ages:
            check(f'mode_by_architecture/{age}', [
                (cell(seed, 'skewed', 'K1', age) - cell(seed, 'balanced', 'K1', age))
                - (cell(seed, 'skewed', 'T1', age) - cell(seed, 'balanced', 'T1', age)) for seed in seeds], unit)
    assert len(r['paired_contrasts']) * 2 == v['crossed_interval_coordinates_recomputed'] == 24
    gate = {}
    for arm in arms:
        e = r['paired_contrasts'][f'skew_minus_balanced/{arm}/{ages[1]}']['percentage_points']
        gate[arm] = e['mean'] >= 5 and e['positive_fit_seeds'] >= 2 and e['crossed_seed_and_shared_group_95_percentile_interval'][0] > 0
    assert gate == r['late_repetition_sufficiency_gate_by_arm']
    assert all(gate.values()) == r['late_repetition_sufficiency_gate_passed']
    print('Verified public chain, 24 fixed endpoints, 24 point-estimate coordinates, and the prespecified decision.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('result', nargs='?', type=Path, default=REPO /
                     'results/general_benchmarks_evidence_loss/ld-modular-fixed-roster-repetition.json')
    verify(cli.parse_args().result)
