"""Freeze and fit the generated p31 fixed-roster repetition comparison."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PLAN_PIN = 'bed3f1c02a7d6d29af0c1620bda949ebaac2372c3bf318a0517e3fca0308bb0c'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(data, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write('\n')


def commit(array):
    return sha256(np.asarray(array, dtype='<i8').tobytes()).hexdigest()


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def setup(repo):
    path = HERE / 'protocol.json'
    assert digest(path) == PLAN_PIN
    p = load(path)
    for relative, pin in p['public_sources'].items():
        assert digest(repo / relative) == pin, relative
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / 'scripts/replay_inputs/modular_smallprime_fourier'))
    import fit_study as helpers
    helpers.REPO = repo
    ref = helpers.configured_runtime(p)
    return p, helpers, ref


def groups(p):
    prime = p['prime']
    all_pairs = np.asarray([(a, b) for a in range(prime) for b in range(a, prime)], dtype=np.int64)
    h = p['historical_unordered_id_exclusions_only']
    prior_seeds = [h['prior_coverage_split_seed'], *(
        seed + h['smallprime_fourier_split_seed_offset']
        for seed in h['smallprime_fourier_holdout_previous_fit_seeds'])]
    barred = np.zeros(len(all_pairs), dtype=bool)
    for seed, boundary in zip(prior_seeds, [h['prior_coverage_first_nonfit_group_index']] +
                              [h['smallprime_fourier_first_nonfit_group_index']] * 3, strict=True):
        barred[rng(seed).permutation(len(all_pairs))[boundary:]] = True
    perm = rng(p['global_split_seed']).permutation(len(all_pairs))
    eligible = perm[~barred[perm]]
    dev_size, final_size = p['development_groups'], p['final_groups']
    n = dev_size + final_size
    assert len(eligible) >= n, ('insufficient fresh group IDs', len(eligible), n)
    dev, final = eligible[:dev_size], eligible[dev_size:n]
    exclusion = set(eligible[:n].tolist())
    fit = np.asarray([i for i in perm if i not in exclusion], dtype=np.int64)
    assert len(fit) == p['fit_groups'] and len(set(fit.tolist()) | exclusion) == len(all_pairs)
    assert not barred[dev].any() and not barred[final].any() and len(set(dev.tolist()) & set(final.tolist())) == 0
    return all_pairs[fit], all_pairs[dev], all_pairs[final], int(barred.sum()), len(eligible)


def roles(p, pool, seed):
    select = rng(seed + p['sampling_seed_offsets']['role'])
    prime = p['prime']
    y = pool.sum(1) % prime
    non_diag = pool[:, 0] < pool[:, 1]
    menu = {label: iter(select.permutation(np.flatnonzero((y == label) & non_diag))[:-2])
            for label in range(prime)}
    rare = np.zeros(len(pool), dtype=bool)
    count = 0
    while count < p['rare_offdiagonal_groups_per_seed']:
        previous = count
        for label in select.permutation(prime):
            item = next(menu[int(label)], None)
            if item is not None:
                rare[item] = True
                count += 1
                if count == p['rare_offdiagonal_groups_per_seed']:
                    break
        assert count > previous
    assert count == int(rare.sum()) and not (rare & ~non_diag).any()
    assert min(np.bincount(y[(~rare) & non_diag], minlength=prime)) >= 2
    return rare


def cycle(generator, menu, n):
    assert len(menu)
    if not n:
        return np.empty(0, dtype=np.int64)
    return np.concatenate([generator.permutation(menu) for _ in range((n + len(menu) - 1) // len(menu))])[:n]


def schedule(p, pool, rows, seed):
    x, y, owner = (item.numpy() for item in rows)
    rare = roles(p, pool, seed)
    is_rare = rare[owner]
    orient = np.sign(x[:, 1] - x[:, 0])
    off = p['sampling_seed_offsets']
    count = len(y)
    total = p['batch_size'] * p['maximum_total_steps']
    balanced = cycle(rng(seed + off['base_order']), np.arange(count), total)
    rare_tail = np.flatnonzero(is_rare[balanced[count:]]) + count
    by_rare_row = rare_tail[np.argsort(balanced[rare_tail], kind='stable')]
    sizes = np.bincount(balanced[by_rare_row], minlength=count)
    starts = np.concatenate(([0], sizes.cumsum()))
    phases = rng(seed + off['retention_phase']).integers(p['rare_retention_period_after_shared_start'], size=len(rare))
    excluded = []
    for row in np.flatnonzero(is_rare):
        visits = by_rare_row[starts[row]:starts[row + 1]]
        keep = np.arange(len(visits)) % 4 == phases[owner[row]]
        assert int(keep.sum()) in (len(visits) // 4, (len(visits) + 3) // 4)
        excluded.append(visits[~keep])
    replace = np.sort(np.concatenate(excluded))
    skewed = balanced.copy()
    redirect = rng(seed + off['control_redirect'])
    for label, direction in product(range(p['prime']), (-1, 1)):
        indices = replace[(y[balanced[replace]] == label) & (orient[balanced[replace]] == direction)]
        menu = np.flatnonzero((~is_rare) & (y == label) & (orient == direction))
        assert len(menu) >= 2
        skewed[indices] = cycle(redirect, menu, len(indices))
    assert np.array_equal(np.sort(balanced[:count]), np.arange(count))
    assert np.array_equal(skewed[:count], balanced[:count])
    assert np.array_equal(y[balanced], y[skewed]) and np.array_equal(orient[balanced], orient[skewed])
    assert np.array_equal(np.flatnonzero(skewed != balanced), replace)
    assert is_rare[balanced[replace]].all() and not is_rare[skewed[replace]].any()

    receipt = {}
    thresholds = p['exposure_gates']
    for age in p['scored_ages']:
        n = age * p['batch_size']
        baseline = np.bincount(balanced[:n], minlength=count)
        treatment = np.bincount(skewed[:n], minlength=count)
        assert baseline.min() >= 1 and treatment.min() >= 1
        assert baseline.max() - baseline.min() <= 1
        assert stress_ok(baseline, treatment, is_rare)
        retention = (treatment[is_rare].sum() - is_rare.sum()) / (baseline[is_rare].sum() - is_rare.sum())
        replaced = int(np.searchsorted(replace, n, side='left'))
        fraction = replaced / n
        assert thresholds['minimum_rare_retained_fraction_after_full_start_at_each_scored_age'] <= retention <= thresholds['maximum_rare_retained_fraction_after_full_start_at_each_scored_age']
        assert thresholds['minimum_replacement_fraction_in_whole_stream_at_each_scored_age'] <= fraction <= thresholds['maximum_replacement_fraction_in_whole_stream_at_each_scored_age']
        receipt[str(age)] = {
            'events': n, 'all_ordered_rows_in_each_condition': count, 'replaced_events': replaced,
            'replaced_fraction': fraction, 'rare_retention_fraction_after_shared_first_cycle': float(retention),
            'balanced_ordered_row_exposures_range': [int(baseline.min()), int(baseline.max())],
            'skewed_rare_ordered_row_exposures_range': [int(treatment[is_rare].min()), int(treatment[is_rare].max())],
            'skewed_common_ordered_row_exposures_range': [int(treatment[~is_rare].min()), int(treatment[~is_rare].max())],
            'ordered_row_exposure_count_sha256': {'balanced': commit(baseline), 'skewed': commit(treatment)},
        }
    streams = {'balanced': balanced.reshape(-1, p['batch_size']), 'skewed': skewed.reshape(-1, p['batch_size'])}
    meta = {'fit_roster_sha256': commit(pool), 'common_first_ordered_roster_cycle_sha256': commit(balanced[:count]),
            'rare_group_identity_sha256': commit(pool[rare]), 'rare_groups': int(rare.sum()),
            'order_sha256': {mode: commit(values) for mode, values in streams.items()},
            'labels_sha256': commit(y[balanced]), 'orientation_sha256': commit(orient[balanced]), 'scored_ages': receipt}
    return streams, meta


def stress_ok(baseline, treatment, rare):
    return (treatment[rare] < baseline[rare]).all() and (treatment[~rare] >= baseline[~rare]).all()


def cases(p):
    return list(product(p['paired_seeds'], p['repetition_modes'], p['paired_arms']))


def freeze(p, base, ref, work):
    fit, dev, final, barred, candidates = groups(p)
    cfg = p['toy_cpu_gate']
    q = cfg['prime']
    toy = np.asarray([(a, b) for a in range(q) for b in range(a, q)], dtype=np.int64)
    x, y, _ = base.materialize(q, toy)
    phase = np.exp(2j * np.pi * np.arange(q) / q)
    ideal = (phase[x[:, 0].numpy()] * phase[x[:, 1].numpy()])[:, None] * phase.conjugate()
    assert np.array_equal(ideal.real.argmax(1), y.numpy())
    models, sizes = base.model_pair(ref, p, 936791, q)
    elapsed = {}
    for arm, model in models.items():
        opt = base.make_optimizer(model, p)
        for _ in range(cfg['warmup_steps']):
            base.step(model, opt, x[:128], y[:128])
        before = perf_counter()
        for _ in range(cfg['timed_steps']):
            loss = base.step(model, opt, x[:128], y[:128])
        elapsed[arm] = (perf_counter() - before) / cfg['timed_steps']
        assert torch.isfinite(loss)
    projected = 2 * len(p['paired_seeds']) * p['maximum_total_steps'] * sum(elapsed.values())
    passed = projected <= cfg['max_projected_12_fit_serial_seconds']
    save(work / 'preflight.json', {'plan_sha256': PLAN_PIN, 'trainer_sha256': digest(Path(__file__)),
          'toy_exact_rows': len(y), 'torch': torch.__version__, 'torch_threads': torch.get_num_threads(),
          'toy_parameters': sizes, 'mean_toy_step_seconds_by_arm': elapsed, 'projected_serial_seconds': projected, 'passed': passed})
    assert passed, ('CPU budget', projected)
    fit_rows = base.materialize(p['prime'], fit)
    meta = {}
    for seed in p['paired_seeds']:
        _, schedule_receipt = schedule(p, fit, fit_rows, seed)
        paired, counts = base.model_pair(ref, p, seed, p['prime'])
        with torch.no_grad():
            diff = float((paired['T1'](fit_rows[0]) - paired['K1'](fit_rows[0])).abs().max())
        assert diff <= p['model']['max_initial_logit_difference']
        meta[str(seed)] = {**schedule_receipt, 'max_initial_fit_roster_logit_difference': diff}
        assert len({value['rare_group_identity_sha256'] for value in meta.values()}) == len(meta)
    save(work / 'frozen-manifest.json', {
        'protocol': p['protocol'], 'plan_sha256': PLAN_PIN, 'trainer_sha256': digest(Path(__file__)),
        'preflight_sha256': digest(work / 'preflight.json'), 'torch': torch.__version__, 'threads': torch.get_num_threads(),
        'prior_eval_memberships_excluded': barred, 'fresh_eval_roster_candidate_count': candidates,
        'unordered_roster_sha256': dict(zip(('fit', 'development', 'final'), map(commit, (fit, dev, final)), strict=True)),
        'architecture_trainable_parameters': counts, 'schedule_by_seed': meta, 'final_inputs_or_targets_materialized': False,
    })
    print(f'CPU and repetition gates passed. {candidates} candidate fresh evaluation IDs, {projected:.1f}s serial CPU projection.')


def manifest(p, work):
    path = work / 'frozen-manifest.json'
    m = load(path)
    assert m['plan_sha256'] == PLAN_PIN and m['protocol'] == p['protocol']
    assert m['trainer_sha256'] == digest(Path(__file__)) and m['preflight_sha256'] == digest(work / 'preflight.json')
    assert (m['torch'], m['threads']) == (torch.__version__, torch.get_num_threads())
    assert not m['final_inputs_or_targets_materialized']
    return m, digest(path)


def train(p, base, ref, work, seed, mode, arm):
    m, pin = manifest(p, work)
    fit, dev, final, _, _ = groups(p)
    assert list(map(commit, (fit, dev, final))) == [m['unordered_roster_sha256'][key] for key in ('fit', 'development', 'final')]
    train_rows = base.materialize(p['prime'], fit)
    dev_rows = base.materialize(p['prime'], dev)
    pair, size = base.model_pair(ref, p, seed, p['prime'])
    assert size == m['architecture_trainable_parameters']
    streams, audit = schedule(p, fit, train_rows, seed)
    frozen = m['schedule_by_seed'][str(seed)]
    assert all(frozen[key] == value for key, value in audit.items())
    sequence = torch.from_numpy(streams[mode])
    model = pair[arm]
    opt = base.make_optimizer(model, p)
    named = f'{seed}-{mode}-{arm}'
    trace, checkpoints = {}, {}
    start = perf_counter()
    for age in range(p['maximum_total_steps'] + 1):
        if age:
            row = sequence[age - 1]
            opt_loss = base.step(model, opt, train_rows[0][row], train_rows[1][row])
        if age in p['validation_ages']:
            trace[age] = {'fit': base.score(model, train_rows), 'development': base.score(model, dev_rows)}
            assert all(np.isfinite(v['mean_group_nll']) for v in trace[age].values())
            assert not age or torch.isfinite(opt_loss)
        if age in p['scored_ages']:
            path = work / f'checkpoint-{named}-{age}.pt'
            with path.open('xb') as handle:
                torch.save({'binding': (seed, mode, arm, age, pin), 'weights': model.state_dict()}, handle)
            checkpoints[str(age)] = digest(path)
    assert {int(v['step']) for v in opt.state.values()} == {p['maximum_total_steps']}
    save(work / f'fit-{named}.json', {
        'protocol': p['protocol'], 'plan_sha256': PLAN_PIN, 'frozen_manifest_sha256': pin, 'seed': seed, 'mode': mode, 'arm': arm,
        'steps': p['maximum_total_steps'], 'parameter_count': size[arm], 'order_sha256': audit['order_sha256'][mode],
        'labels_sha256': audit['labels_sha256'], 'orientation_sha256': audit['orientation_sha256'],
        'checkpoints': checkpoints, 'fit_and_development_ages': trace,
        'seconds_optimizer_and_scheduled_diagnostics': perf_counter() - start, 'final_inputs_or_targets_materialized': False,
    })
    print(f'Fixed fit {named} complete.', flush=True)


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--repo', type=Path, required=True)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('stage', choices=('freeze', 'fit'))
    cli.add_argument('--index', type=int, choices=range(12))
    args = cli.parse_args()
    if (args.index is not None) != (args.stage == 'fit'):
        cli.error('--index is required for fit only')
    p, base, ref = setup(args.repo.resolve())
    work = args.work.resolve()
    if args.stage == 'freeze':
        work.mkdir(mode=0o700)
        freeze(p, base, ref, work)
    else:
        train(p, base, ref, work, *cases(p)[args.index])


if __name__ == '__main__':
    main()
