"""Independent, generated-only E177 arithmetic and literal native mask audit."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import floor, fsum, isclose
from pathlib import Path
from statistics import fmean
from sys import path as module_path
from types import SimpleNamespace

import numpy as np
import torch

SOURCE_PINS = {
    'grade.py': 'a73af58bdb442eda19ecf59f7fa7b8c6511f9dcd0c4aaa3de735f654f871471a',
    'distal_geometry.py': '69224d0d540e1b7c613c91bd2e88c95d49e8103adb771a5f38b118195b611c2c',
    'geometry.py': 'c61e7fdf4238ec6c520c8398c0c1fc4e6dfb4208aee17e44eed3c4300ee7094c',
    'plan.json': 'd2dab1ff80b5a665752820d2658916c722e51aa2bb20cd94239810d765872180',
}
SUBTRACTIONS = {
    'local_minus_full': ('local', 'full'),
    'local_minus_target': ('local', 'target'),
    'sham_minus_target': ('sham', 'target'),
    'local_minus_sham': ('local', 'sham'),
    'full_minus_target': ('full', 'target'),
}
FIELDS = ('word_accuracy', 'word_nll', 'token_nll')
QUANTILES = (.025, .975)
STATS = {'bootstrap_seed': 872340, 'bootstrap_draws': 8192}


def exact(value, expected):
    if value is None or expected is None:
        assert value is expected
    elif isinstance(value, list):
        assert len(value) == len(expected)
        for a, b in zip(value, expected, strict=True):
            exact(a, b)
    else:
        assert isclose(value, expected, abs_tol=2e-13, rel_tol=0.0), (value, expected)


def likelihood_rows(denominator, target_gain, sham_gain, seed=0):
    n = len(denominator)
    local = [12. + 2 * seed + i for i in range(n)]
    deltas = {'full': denominator, 'local': [0.] * n, 'target': target_gain, 'sham': sham_gain}
    return {name: [{'greedy_word': int((i + (arm % 3) + seed) % 3 == 1), 'word_nll': u - d}
                   for i, (u, d) in enumerate(zip(local, signed, strict=True))]
            for arm, (name, signed) in enumerate(deltas.items())}


def quantile(values, q):
    ordered = sorted(values)
    location = q * (len(values) - 1)
    lo = floor(location)
    if lo == location:
        return ordered[lo]
    return ordered[lo] + (location - lo) * (ordered[lo + 1] - ordered[lo])


def sampled_rows(groups, count, draws, seed):
    lookup = {g: [i for i, v in enumerate(groups) if v == g] for g in sorted(set(groups))}
    cluster = list(lookup.values())
    rng = np.random.default_rng(seed)
    paired_seeds = rng.integers(0, count, (draws, count)).tolist()
    for start in range(0, draws, 64):
        block = paired_seeds[start:start + 64]
        group_ids = rng.integers(0, len(cluster), (len(block), len(cluster))).tolist()
        for seeds, chosen in zip(block, group_ids, strict=True):
            yield seeds, [row for group in chosen for row in cluster[group]]


def scalar_stat(pool, seeds, indices, target_counts, arm_a, arm_b, metric):
    def contrasts():
        for s in seeds:
            for i in indices:
                left, right = pool[s][arm_a][i], pool[s][arm_b][i]
                field = 'greedy_word' if metric == 'word_accuracy' else 'word_nll'
                yield left[field] - right[field]

    scale = sum(target_counts[i] for i in indices) if metric == 'token_nll' else len(indices)
    return fsum(contrasts()) / (len(seeds) * scale)


def oracle_reference(pool, groups, counts):
    n = len(groups)
    samples = list(sampled_rows(groups, len(pool), STATS['bootstrap_draws'], STATS['bootstrap_seed']))
    all_seeds, all_rows = range(len(pool)), range(n)
    each = {}
    for name, (a, b) in SUBTRACTIONS.items():
        for metric in FIELDS:
            key = f'{name}_{metric}'
            point = scalar_stat(pool, all_seeds, all_rows, counts, a, b, metric)
            values = [scalar_stat(pool, seeds, rows, counts, a, b, metric) for seeds, rows in samples]
            each[key] = point, values
    den_point, den = each['local_minus_full_word_nll']
    invalid = sum(value <= 0 for value in den)
    fractions = {}
    for arm in ('target', 'sham'):
        num_point, num = each[f'local_minus_{arm}_word_nll']
        valid = invalid == 0 and den_point > 0
        fractions[arm] = {'effect': num_point / den_point if valid else None,
                          'conditional_95': [quantile([a / b for a, b in zip(num, den, strict=True)], q)
                                             for q in QUANTILES] if valid else None,
                          'nonpositive_bootstrap_denominators': invalid,
                          'descriptive_ratio_when_point_denominator_positive': num_point / den_point if den_point > 0 else None}
    return each, fractions


def grade_audit(grade, cfg):
    group, token_counts = [8, 4, 4, 2], [1, 2, 5, 1]
    cases = {
        'crossed_heterogeneous': [likelihood_rows([1, 2 + s, 8 - s, 7], [1, 3 - s, 1, 4], [0, 1, 1, 0], s)
                                  for s in range(3)],
        'above_one_unclipped': [likelihood_rows([1, 2, 3, 4], [2, 4, 6, 8], [0, 1, 0, 1])],
        'negative_unclipped': [likelihood_rows([1, 2, 3, 4], [-1, -3, -2, -2], [0, 1, -1, 0])],
        'positive_point_with_nonpositive_draws': [likelihood_rows([3, 2, 2, -1], [4, 1, 1, 2], [0, 0, 0, 0])],
        'zero_point_all_divisions_invalid': [likelihood_rows([0, 0, 0, 0], [2, 3, 1, 5], [0, 0, 0, 0])],
        'negative_point_all_divisions_invalid': [likelihood_rows([-1, -2, -1, -4], [2, 3, 1, 5], [0, 0, 0, 0])],
    }
    receipt = {}
    for name, pool in cases.items():
        # Reconstruct blind roles on half the rows and exercise the actual unblinder.
        truth = {str(i): {'group': g, 'target_mode': 'keep_b' if i % 2 else 'keep_a'}
                 for i, g in enumerate(group)}
        check = []
        for seed in pool:
            wire = {k: seed[k] for k in ('local', 'full')}
            wire['keep_a'] = [seed['sham' if i % 2 else 'target'][i] for i in range(len(group))]
            wire['keep_b'] = [seed['target' if i % 2 else 'sham'][i] for i in range(len(group))]
            unblinded = grade.unblind(wire, truth)
            assert unblinded == seed
            check.append(grade.vectors(unblinded))
        actual = grade.bootstrap(np.stack(check), group, token_counts, STATS, len(pool) == 3)
        values, fraction = oracle_reference(pool, group, token_counts)
        for key, (point, draws) in values.items():
            exact(actual[key]['effect'], point)
            exact(actual[key]['conditional_95'], [quantile(draws, q) for q in QUANTILES])
            if len(pool) == 3:
                contrast, metric = next((q, p) for q in SUBTRACTIONS for p in FIELDS if f'{q}_{p}' == key)
                a, b = SUBTRACTIONS[contrast]
                per_seed = [scalar_stat(pool, [i], range(len(group)), token_counts, a, b, metric)
                            for i in range(len(pool))]
                exact(list(actual[key]['per_seed'].values()), per_seed)
        current = actual['word_nll_recovered_fraction']
        for key in current:
            exact(current[key], fraction['target'][key])
        if current['conditional_95'] is None:
            assert not grade.decisions(actual, .9, cfg)['recovered_fraction']
        receipt[name] = {'verified_registered_fraction': current,
                         'independent_sham_fraction_reference': fraction['sham'],
                         'independent_positive_point_ratio': fraction['target']['descriptive_ratio_when_point_denominator_positive']}
    assert receipt['above_one_unclipped']['verified_registered_fraction']['effect'] == 2.
    assert receipt['negative_unclipped']['verified_registered_fraction']['effect'] == -.8
    assert receipt['positive_point_with_nonpositive_draws']['verified_registered_fraction']['effect'] is None
    assert receipt['positive_point_with_nonpositive_draws']['independent_positive_point_ratio'] > 0
    unequal = cases['crossed_heterogeneous']
    mean_of_ratios = fmean((row['local'][i]['word_nll'] - row['target'][i]['word_nll']) /
                           (row['local'][i]['word_nll'] - row['full'][i]['word_nll'])
                           for row in unequal for i in range(len(group)))
    ratio = receipt['crossed_heterogeneous']['verified_registered_fraction']['effect']
    assert abs(mean_of_ratios - ratio) > .1
    assert grade.fixture(cfg)
    return {'grade_cases': receipt, 'ratio_of_paired_means': ratio, 'mean_of_individual_ratios': mean_of_ratios,
            'ordinary_contrast_metrics_verified_per_case': len(SUBTRACTIONS) * len(FIELDS),
            'exact_own_scalar_resampling': True, 'all_blinds_recovered': True}


class RecordedStack:
    def __init__(self):
        self.active_keys = None

    def context(self, valid, use_cache):
        assert use_cache is False
        self.active_keys = valid.clone()

    def reset(self):
        self.active_keys = None


def geometry_audit(native):
    torch.set_num_threads(1)
    rows = [
        {'id': 0, 'context': list(range(10, 44)), 'target': [100],
         'keep_a_key_positions': [0], 'keep_b_key_positions': [1]},
        {'id': 1, 'context': list(range(11, 61)), 'target': [101, 102],
         'keep_a_key_positions': [4, 5], 'keep_b_key_positions': [8, 9]},
        {'id': 2, 'context': list(range(12, 71)), 'target': [103, 104, 105],
         'keep_a_key_positions': [23, 24], 'keep_b_key_positions': [17, 18]},
    ]
    width = 64
    batch = native.build(torch, rows, width, 0, 'cpu')
    stack = RecordedStack()
    inputs = []

    def traverse(**kwargs):
        inputs.append({**kwargs, 'adapter_key_filter': stack.active_keys})
        return SimpleNamespace(last_hidden_state=kwargs['input_ids'].float()[:, :, None])

    decoder = native.Decoder(torch, SimpleNamespace(model=traverse), stack)
    for mode in native.MODES:
        decoder.hidden(batch, mode)
    allowed, counts, total_bits = {}, Counter(), 0
    for mode, forward in zip(native.MODES, inputs, strict=True):
        assert forward['use_cache'] is False and torch.equal(forward['input_ids'], batch.ids)
        assert torch.equal(forward['position_ids'], batch.positions)
        allowed[mode] = []
        for i, row in enumerate(rows):
            n, t = len(row['context']), len(row['target'])
            pad = width - (n + t - 1)
            lo = pad if mode == 'full' else pad + n - 32
            restored = {p + pad for p in row.get(mode + '_key_positions', [])}
            visible = frozenset(range(lo, width)) | restored
            assert forward['adapter_key_filter'][i].nonzero().flatten().tolist() == sorted(visible)
            recorded = forward['attention_mask'][i, 0]
            assert recorded.shape == (width, width)
            for query, line in enumerate(recorded):
                actual = frozenset(line.nonzero().flatten().tolist())
                assert actual == {key for key in visible if key <= query}
                total_bits += width
                if query >= pad + n - 1:
                    counts['scored_key_sets'] += 1
                    assert query in actual and len(actual) >= 32
                    if mode in ('keep_a', 'keep_b'):
                        baseline = allowed['local'][i][query]
                        assert actual - baseline == restored and not baseline - actual
                        counts['restored_key_edges_at_scored_queries'] += len(restored)
                elif not actual and query >= pad:
                    counts['unscored_carrier_rows_without_any_key'] += 1
            allowed[mode].append({q: frozenset(bits.nonzero().flatten().tolist()) for q, bits in enumerate(recorded)})
    counted = sum(len(r['target']) for r in rows)
    assert counts['scored_key_sets'] == len(native.MODES) * counted == 24
    assert counts['restored_key_edges_at_scored_queries'] == 22
    assert total_bits == len(native.MODES) * len(rows) * width ** 2
    return {**counts, 'literal_causal_mask_bits_checked': total_bits, 'both_backbone_and_adapter_mask_observed': True,
            'different_original_left_padding_and_target_widths_verified': len(rows), 'inputs_and_positions_exact_all_views': True}


def main(args):
    for source, h in SOURCE_PINS.items():
        assert sha256((args.stage / source).read_bytes()).hexdigest() == h
    module_path.insert(0, str(args.stage))
    import distal_geometry
    import grade

    cfg = json.loads((args.stage / 'plan.json').read_text())
    result = {'source_sha256': SOURCE_PINS, 'generated_arithmetic': grade_audit(grade, cfg),
              'measured_generated_key_support': geometry_audit(distal_geometry), 'gpu_calls': 0,
              'native_model_likelihood_files_opened': 0, 'private_source_or_roles_files_opened': 0}
    with args.output.open('x') as file:
        json.dump(result, file, sort_keys=True, indent=2, allow_nan=False)
        file.write('\n')
    print('Verified scalar paired arithmetic, invalid divisions, and exact causal key support on generated fixtures.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
