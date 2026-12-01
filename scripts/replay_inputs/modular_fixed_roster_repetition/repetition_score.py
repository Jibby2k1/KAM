"""Seal, evaluate, and independently replay the fixed-roster repetition comparison."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import os

import numpy as np
import torch

from repetition_fit import (PLAN_PIN, cases, commit, digest, groups, load, manifest, save,
                            schedule, setup)


def receipt_chain(p, work):
    m, pin = manifest(p, work)
    fit = {}
    checkpoint = {}
    assert len(list(work.glob('fit-*.json'))) == len(cases(p))
    for seed, mode, arm in cases(p):
        file = work / f'fit-{seed}-{mode}-{arm}.json'
        row = load(file)
        fit[file.name] = digest(file)
        assert row['protocol'] == p['protocol'] and row['plan_sha256'] == PLAN_PIN
        assert (row['seed'], row['mode'], row['arm'], row['frozen_manifest_sha256']) == (seed, mode, arm, pin)
        assert not row['final_inputs_or_targets_materialized'] and row['steps'] == p['maximum_total_steps']
        assert row['parameter_count'] == m['architecture_trainable_parameters'][arm]
        planned = m['schedule_by_seed'][str(seed)]
        assert row['order_sha256'] == planned['order_sha256'][mode]
        assert row['labels_sha256'] == planned['labels_sha256'] and row['orientation_sha256'] == planned['orientation_sha256']
        assert set(map(int, row['fit_and_development_ages'])) == set(p['validation_ages'])
        assert set(map(int, row['checkpoints'])) == set(p['scored_ages'])
        for meter in row['fit_and_development_ages'].values():
            for split, expected_groups in (('fit', p['fit_groups']), ('development', p['development_groups'])):
                assert meter[split]['groups'] == expected_groups
                assert np.isfinite(meter[split]['mean_group_nll'])
        for age in p['scored_ages']:
            weight = work / f'checkpoint-{seed}-{mode}-{arm}-{age}.pt'
            assert digest(weight) == row['checkpoints'][str(age)]
            checkpoint[weight.name] = row['checkpoints'][str(age)]
    assert set(checkpoint) == {path.name for path in work.glob('checkpoint-*.pt')}
    return m, pin, fit, checkpoint


def expected_seal(p, work, m, pin, fit, checkpoint):
    lock = load(work / 'score-source-lock.json')
    assert lock['plan_sha256'] == PLAN_PIN and lock['score_sha256'] == digest(Path(__file__))
    assert lock['development_or_final_outcomes_read'] == 0
    return {
        'protocol': p['protocol'], 'plan_sha256': PLAN_PIN, 'trainer_sha256': m['trainer_sha256'],
        'score_sha256': lock['score_sha256'], 'frozen_manifest_sha256': pin,
        'score_source_lock_sha256': digest(work / 'score-source-lock.json'),
        'fit_receipt_sha256_by_name': fit, 'checkpoint_sha256_by_name': checkpoint,
        'final_unordered_group_id_commitment': m['unordered_roster_sha256']['final'],
        'no_validation_selection_or_fourier': True, 'scored_ages': p['scored_ages'],
        'final_inputs_targets_or_results_materialized': False,
    }


def select(p, work):
    factors = receipt_chain(p, work)
    save(work / 'seal.json', expected_seal(p, work, *factors))
    print('All twelve fit receipts and twenty-four fixed final endpoints sealed.')


def check_seal(p, work):
    factors = receipt_chain(p, work)
    path = work / 'seal.json'
    assert load(path) == expected_seal(p, work, *factors)
    return factors[0], factors[1], factors[3], digest(path)


def open_header(p, m, seal):
    return {
        'protocol': p['protocol'], 'plan_sha256': PLAN_PIN, 'seal_before_final_sha256': seal,
        'final_unordered_group_id_commitment': m['unordered_roster_sha256']['final'],
        'stage': 'before_materializing_final_group_rows_and_targets',
    }


def scored_cells(p, base, ref, work, state, manual=False):
    m, pin, checkpoints, _ = state
    _, _, f, _, _ = groups(p)
    assert commit(f) == m['unordered_roster_sha256']['final']
    x, y, owner = base.materialize(p['prime'], f)
    result = {}
    for (seed, mode, arm), age in product(cases(p), p['scored_ages']):
        path = work / f'checkpoint-{seed}-{mode}-{arm}-{age}.pt'
        assert digest(path) == checkpoints[path.name]
        cached = torch.load(path, weights_only=True, map_location='cpu')
        assert cached['binding'] == (seed, mode, arm, age, pin)
        model = base.model_pair(ref, p, seed, p['prime'])[0][arm].eval()
        model.load_state_dict(cached['weights'], strict=True)
        with torch.no_grad():
            logits = model(x)
            if manual:
                loss = torch.nn.functional.cross_entropy(logits, y, reduction='none').double().numpy()
                hit = logits.argmax(1).eq(y).numpy()
                group = owner.numpy()
                loss = np.array([loss[group == i].mean() for i in range(p['final_groups'])])
                hit = np.array([hit[group == i].all() for i in range(p['final_groups'])])
            else:
                loss, hit = (col.numpy() for col in base.group_values(logits, y, owner))
        label = f'{seed}/{mode}/{arm}/{age}'
        result[f'{label}/nll'], result[f'{label}/correct'] = loss, hit
    return result


def contrast_terms(p):
    ages = p['scored_ages']
    for arm, age in product(p['paired_arms'], ages):
        yield f'skew_minus_balanced/{arm}/{age}', [(1, 'skewed', arm, age), (-1, 'balanced', arm, age)]
    for arm, mode in product(p['paired_arms'], p['repetition_modes']):
        yield f'late_minus_early/{arm}/{mode}', [(1, mode, arm, ages[1]), (-1, mode, arm, ages[0])]
    for arm in p['paired_arms']:
        yield f'mode_by_age/{arm}', [(1, 'skewed', arm, ages[1]), (-1, 'balanced', arm, ages[1]),
                                    (-1, 'skewed', arm, ages[0]), (1, 'balanced', arm, ages[0])]
    for age in ages:
        yield f'mode_by_architecture/{age}', [(1, 'skewed', 'K1', age), (-1, 'balanced', 'K1', age),
                                              (-1, 'skewed', 'T1', age), (1, 'balanced', 'T1', age)]


def summary(p, arrays):
    cells = {}
    for (seed, mode, arm), age in product(cases(p), p['scored_ages']):
        key = f'{seed}/{mode}/{arm}/{age}'
        nll, hits = arrays[key + '/nll'], arrays[key + '/correct']
        assert len(nll) == len(hits) == p['final_groups'] and np.isfinite(nll).all()
        cells[key] = {'nll_nats': float(nll.mean()), 'strict_group_correct': int(hits.sum()), 'total_groups': len(hits)}

    generator = np.random.Generator(np.random.PCG64(p['bootstrap']['seed']))
    ns = len(p['paired_seeds'])
    groups_n = p['final_groups']
    draws = p['bootstrap']['draws']
    seeds = generator.integers(ns, size=(draws, ns))
    groups_ = generator.integers(groups_n, size=(draws, groups_n))
    effects = {}
    for name, terms in contrast_terms(p):
        entries = {}
        for metric, unit, scale in [('correct', 'percentage_points', 100), ('nll', 'nats', 1)]:
            panel = np.array([sum(coef * arrays[f'{seed}/{mode}/{arm}/{age}/{metric}'].astype(float)
                                  for coef, mode, arm, age in terms) for seed in p['paired_seeds']]) * scale
            crossed = panel[seeds[:, :, None], groups_[:, None, :]].mean(axis=(1, 2))
            signed = panel.mean(axis=1)
            entries[unit] = {
                'mean': float(panel.mean()), 'by_fit_seed': signed.tolist(),
                'crossed_seed_and_shared_group_95_percentile_interval': np.quantile(crossed, [.025, .975]).tolist(),
                'positive_fit_seeds': int((signed > 0).sum()),
            }
        effects[name] = entries
    late = {arm: effects[f'skew_minus_balanced/{arm}/{p["scored_ages"][1]}']['percentage_points']
            for arm in p['paired_arms']}
    status = {arm: cell['mean'] >= 5 and cell['positive_fit_seeds'] >= 2 and
              cell['crossed_seed_and_shared_group_95_percentile_interval'][0] > 0 for arm, cell in late.items()}
    return cells, effects, status


def evaluate(p, base, ref, work):
    state = check_seal(p, work)
    m, pin, _, seal = state
    path = work / 'final-open.json'
    save(path, open_header(p, m, seal))
    arrays = scored_cells(p, base, ref, work, state)
    cells, effects, gate = summary(p, arrays)
    rows = work / 'private-final-groups.npz'
    with rows.open('xb') as file:
        np.savez_compressed(file, **arrays)
    save(work / 'aggregate.json', {
        'protocol': p['protocol'], 'plan_sha256': PLAN_PIN, 'frozen_manifest_sha256': pin,
        'seal_sha256': seal, 'final_open_sha256': digest(path), 'private_group_metric_sha256': digest(rows),
        'scored_fits': 12, 'scored_endpoints': len(cells), 'common_final_unordered_groups': p['final_groups'],
        'aggregate_by_fit_mode_arm_age': cells, 'paired_contrasts': effects,
        'late_repetition_sufficiency_gate_by_arm': gate, 'late_repetition_sufficiency_gate_passed': all(gate.values()),
        'previous_checkpoints_outcomes_or_case_rows_opened': 0,
    })
    print('All fixed acquisition endpoints evaluated.')


def verify(p, base, ref, work):
    state = check_seal(p, work)
    m, pin, _, seal = state
    assert load(work / 'final-open.json') == open_header(p, m, seal)
    path = work / 'aggregate.json'
    out = load(path)
    assert out['frozen_manifest_sha256'] == pin and out['seal_sha256'] == seal
    assert out['final_open_sha256'] == digest(work / 'final-open.json')
    raw = work / 'private-final-groups.npz'
    assert out['private_group_metric_sha256'] == digest(raw)
    manual = scored_cells(p, base, ref, work, state, manual=True)
    with np.load(raw, allow_pickle=False) as values:
        assert set(values.files) == set(manual)
        for key in values.files:
            np.testing.assert_array_equal(values[key], manual[key])
    cells, effects, gate = summary(p, manual)
    assert len(cells) == out['scored_endpoints'] == 24 and len(effects) == 12
    assert cells == out['aggregate_by_fit_mode_arm_age'] and effects == out['paired_contrasts']
    assert gate == out['late_repetition_sufficiency_gate_by_arm'] and all(gate.values()) == out['late_repetition_sufficiency_gate_passed']
    pool, _, _, _, _ = groups(p)
    train = base.materialize(p['prime'], pool)
    count = 0
    for seed in p['paired_seeds']:
        tables, audit = schedule(p, pool, train, seed)
        assert all(m['schedule_by_seed'][str(seed)][key] == value for key, value in audit.items())
        x, y, owner = (value.numpy() for value in train)
        a, b = tables['balanced'].ravel(), tables['skewed'].ravel()
        assert np.array_equal(y[a], y[b])
        assert np.array_equal(np.sign(x[a, 1] - x[a, 0]), np.sign(x[b, 1] - x[b, 0]))
        assert len(np.unique(owner[a])) == len(np.unique(owner[b])) == p['fit_groups']
        count += len(a)
    save(work / 'replay.json', {
        'protocol': p['protocol'], 'plan_sha256': PLAN_PIN, 'aggregate_sha256': digest(path),
        'seal_sha256': seal, 'source_sha256': digest(Path(__file__)),
        'scored_endpoints_with_independent_group_reduction': len(cells),
        'crossed_interval_coordinates_recomputed': len(effects) * 2,
        'exact_paired_label_orientation_event_checks': count, 'prior_outcomes_opened': 0,
    })
    print('Independently reproduced twenty-four endpoint vectors and twenty-four interval coordinates.')


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--repo', type=Path, required=True)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('stage', choices=('seal', 'evaluate', 'verify'))
    args = cli.parse_args()
    p, base, ref = setup(args.repo.resolve())
    work = args.work.resolve()
    if args.stage == 'seal':
        select(p, work)
    elif args.stage == 'evaluate':
        evaluate(p, base, ref, work)
    else:
        verify(p, base, ref, work)


if __name__ == '__main__':
    main()
