"""Matched corrupted tapes and exact sign-vs-fit separation."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from paired_e524 import AGES, fit


N = 8
COUNT = 24
SEEDS = tuple(567011 + 31 * i for i in range(COUNT))
BOOTSTRAP_SEED = 567229
BOOTSTRAP_DRAWS = 8192
E524_CODE = 'f30a33c60cd59106d444b7e10889fd9941ee468ad830ad4fda2feeb3037dc4c8'


def separated(q, k):
    return (q < N // 2) != (k < N // 2)


def geometry():
    pairs = [(q, k) for q in range(N) for k in range(N)]
    dense = {(q, k) for q, k in pairs if not separated(q, k)}
    bridge = dense.difference(((0, 0), (4, 4))).union(((0, 4), (4, 0)))
    circular = {(q, (q + d) % N) for q in range(N) for d in range(4)}
    held = tuple((q, k) for q, k in pairs if separated(q, k) and (q, k) not in bridge and (q, k) not in circular)
    assert len(held) == 18
    graphs = {'bridge': tuple(sorted(bridge)), 'circulant': tuple(sorted(circular))}
    for edges in graphs.values():
        assert len(edges) == 32
        assert all(sum(edge[axis] == i for edge in edges) == 4 for axis in (0, 1) for i in range(N))
    return graphs, held


def products(state, edges):
    q, k = np.asarray(edges).T
    return state[..., 0, q] * state[..., 1, k]


def frozen_rows(graphs):
    initial, observed, truth = {}, {}, {}
    gauge = np.tile([1, 1, 1, 1, -1, -1, -1, -1], (2, 1))
    for seed in SEEDS:
        rng = np.random.Generator(np.random.PCG64(seed))
        latent = rng.choice(np.array([-1, 1], dtype=np.int8), (2, N))
        initial[seed] = rng.normal(0., .2, (2, N))
        truth[seed] = np.stack((latent, latent * gauge))
        for name, edges in graphs.items():
            sites = [i for i, (q, k) in enumerate(edges) if separated(q, k)]
            assert len(sites) >= 2
            clean = products(truth[seed], edges).astype(np.int8)
            noised = clean.copy()
            noised[0, sites[0]] *= -1
            noised[1, sites[-1]] *= -1
            assert np.all((clean != noised).sum(axis=1) == 1)
            assert np.array_equal(noised[0], noised[1]) == (name == 'bridge')
            observed[seed, name, 'clean'] = clean
            observed[seed, name, 'one_error'] = noised
    return initial, observed, truth


def exact_oracle(graphs, held, observed, truth):
    # Fix the first factor sign to +1, retaining one representative per global gauge.
    codes = np.arange(1 << (2 * N - 1), dtype=np.uint32)
    bits = (codes[:, None] >> np.arange(2 * N - 1, dtype=np.uint32)) & 1
    rest = np.where(bits != 0, -1, 1).astype(np.int8)
    all_states = np.column_stack((np.ones(len(rest), dtype=np.int8), rest)).reshape(-1, 2, N)
    targets = products(all_states, held)
    report = {}
    for graph, edges in graphs.items():
        design = products(all_states, edges)
        for condition, radius in (('clean', 0), ('one_error', 1)):
            uncertain, correct, eligible_worlds = 0, 0, 0
            for seed in SEEDS:
                actual = products(truth[seed], held)
                for world, tape in enumerate(observed[seed, graph, condition]):
                    allowed = targets[(design != tape).sum(axis=1) <= radius]
                    assert len(allowed) > 0
                    fixed = (allowed.min(axis=0) == allowed.max(axis=0))
                    assert np.all(allowed[0, fixed] == actual[world, fixed])
                    uncertain += int((~fixed).sum())
                    correct += int(fixed.sum())
                    eligible_worlds += 1
            total = eligible_worlds * len(held)
            expected_uncertain = total if graph == 'bridge' and condition == 'one_error' else 0
            assert uncertain == expected_uncertain
            report[f'{graph}/{condition}'] = {'strict_recovery': correct / total,
                                              'fair_recovery': (correct + .5 * uncertain) / total,
                                              'undetermined': uncertain, 'denominator': total}
    return report


def spectral_start(original, edges, y):
    q, k = np.asarray(edges).T
    observed = np.zeros((N, N), dtype=np.float64)
    observed[q, k] = y
    u = original[0].copy()
    for _ in range(64):
        u = observed @ (observed.T @ u)
        size = np.linalg.norm(u)
        assert np.isfinite(size) and size > 0
        u /= size
    v = observed.T @ u
    assert np.linalg.norm(v) > 0
    new = np.stack((u, v))
    norms = np.linalg.norm(original, axis=1)
    new *= (norms / np.linalg.norm(new, axis=1))[:, None]
    dist = np.linalg.norm(new - original, axis=1)/norms
    assert np.max(np.abs(np.linalg.norm(new, axis=1) - norms)) < 1e-12
    return new, dist


def fits(graphs, starts, observed):
    out, doses = {}, []
    for seed in SEEDS:
        for graph, edges in graphs.items():
            for condition in ('clean', 'one_error'):
                for world, tape in enumerate(observed[seed, graph, condition]):
                    raw = starts[seed]
                    spectral, dose = spectral_start(raw, edges, tape)
                    doses.extend(dose.tolist())
                    for name, state in (('random', raw), ('spectral', spectral)):
                        out[seed, graph, condition, world, name] = fit(state, edges, tape)
        for arm in ('random', 'spectral'):
            first, second = (out[seed, 'bridge', 'one_error', world, arm] for world in (0, 1))
            assert all(np.array_equal(first[age][0], second[age][0]) and first[age][1:] == second[age][1:] for age in AGES)
    return out, doses


def mean_and_ci(x, draw):
    mean = float(x.mean())
    ci = np.quantile(x[draw].mean(axis=1), [.025, .975]).tolist()
    return {'point': mean, 'paired_95': ci, 'positive_seeds': int(np.count_nonzero(x > 0)), 'seeds': len(x)}


def grade(graphs, held, observed, truth, outcomes):
    summary, finals = {}, {}
    for graph, edges in graphs.items():
        for condition in ('clean', 'one_error'):
            for arm in ('random', 'spectral'):
                record = {}
                for age in AGES:
                    strict, tied, raw, objectives = [], [], [], []
                    for seed in SEEDS:
                        a, t = 0, 0
                        for world in (0, 1):
                            state, loss, _ = outcomes[seed, graph, condition, world, arm][age]
                            held_signs = np.sign(products(state, held))
                            a += int((held_signs == products(truth[seed][world], held)).sum())
                            t += int((held_signs == 0).sum())
                            raw.append(float((np.sign(products(state, edges)) == observed[seed, graph, condition][world]).mean()))
                            objectives.append(loss)
                        strict.append(a/(2*len(held)))
                        tied.append(t/(2*len(held)))
                    record[str(age)] = {'strict': float(np.mean(strict)), 'tie_rate': float(np.mean(tied)),
                                        'observed_sign_accuracy': float(np.mean(raw)), 'objective': float(np.mean(objectives))}
                    if age in (0, AGES[-1]):
                        finals[graph, condition, arm, age] = np.asarray(strict)
                summary[f'{graph}/{condition}/{arm}'] = record
    draw = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(0, COUNT, (BOOTSTRAP_DRAWS, COUNT))
    estimates = {}
    for starter in ('random', 'spectral'):
        strong = finals['circulant', 'one_error', starter, 2000] - finals['circulant', 'clean', starter, 2000]
        weak = finals['bridge', 'one_error', starter, 2000] - finals['bridge', 'clean', starter, 2000]
        estimates[starter] = mean_and_ci(strong - weak, draw)
    change = finals['circulant', 'one_error', 'spectral', 2000] - finals['circulant', 'one_error', 'random', 2000]
    start = finals['circulant', 'one_error', 'spectral', 0] - finals['circulant', 'one_error', 'random', 0]
    estimates['noisy_circulant_spectral_vs_random_final'] = mean_and_ci(change, draw)
    estimates['noisy_circulant_spectral_vs_random_at_start'] = mean_and_ci(start, draw)
    estimates['noisy_circulant_additional_after_start'] = mean_and_ci(change - start, draw)
    primary = estimates['random']
    return summary, estimates, bool(primary['point'] >= .05 and primary['paired_95'][0] > 0)


def digest_ordered(data):
    return sha256(b''.join(data[k].tobytes() for k in sorted(data))).hexdigest()


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    a = cli.parse_args()
    base = Path(__file__).resolve().with_name('paired_e524.py')
    assert sha256(base.read_bytes()).hexdigest() == E524_CODE
    graphs, held = geometry()
    initial, observed, truth = frozen_rows(graphs)
    oracle = exact_oracle(graphs, held, observed, truth)
    observations, starts = digest_ordered(observed), digest_ordered(initial)
    outcomes, doses = fits(graphs, initial, observed)
    assert observations == digest_ordered(observed) and starts == digest_ordered(initial)
    measure, contrasts, passed = grade(graphs, held, observed, truth, outcomes)
    result = {'generated_only': True, 'signed_number_of_edges': 32, 'degree': 4, 'held_query_key_pairs': len(held),
              'scope': 'fixed-matched-degree-clean-and-one-silent-bit-generated', 'seeds': SEEDS, 'ages': AGES,
              'fits': len(outcomes), 'observations_sha256': observations, 'random_starts_sha256': starts,
              'optimizer_code_sha256': E524_CODE, 'exact_oracle': oracle, 'learned': measure, 'contrasts': contrasts,
              'registered_positive_learned_interaction': passed, 'spectral_relative_displacement_mean': float(np.mean(doses)),
              'noisy_bridge_paired_all_saved_states_equal': True, 'numpy': np.__version__}
    with a.output.open('x') as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
