"""Independent CPU audit. Token-level neural outputs are not stored.
Reconstruct the count reference, verify all available replay fields and aggregate
constraints, then rebuild the score and interval tables from block totals.
"""
from pathlib import Path
from itertools import product
import csv
import json
import math
from hashlib import sha256

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'xpieceoutside-v1'
MODELS = ('dot', 'radial')
ARMS = 'UMBL'
SOURCES = ('XSum', 'arXiv', 'C4')
SEEDS = range(46101, 46110)
VOCAB = 2046
N = 32 * 150


def checked(path):
    digest, name = Path(str(path) + '.sha256').read_text().split()
    assert sha256(path.read_bytes()).hexdigest() == digest and Path(name).name == path.name, path
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def verify_replays():
    raw = ROOT / 'receipts'
    names = {f'{m}-{s}-{a}.npz' for m, s, a in product(MODELS, SEEDS, ARMS)}
    assert names == {p.name for p in raw.glob('*.npz')}
    assert (ROOT / 'RUN.sha256').read_bytes() == (raw / 'RUN.sha256').read_bytes()
    for line in (ROOT / 'RUN.sha256').read_text().splitlines():
        digest, name = line.split()
        if name in ('medfit.npy', 'newsfit.npy'):
            path = ROOT.parent / 'xradial-scale-v1' / name
        elif name.startswith(('medfit-', 'newsfit-')):
            # Span files are checked by the cluster manifest.
            continue
        else:
            path = (OLD if name.endswith('.npy') else ROOT) / name
        assert sha256(path.read_bytes()).hexdigest() == digest, path
    data = {}
    extra = {f'{k}{i}' for k in ('sums', 'maxima', 'groups') for i in range(3)}
    for m, s, a in product(MODELS, SEEDS, ARMS):
        file = f'{m}-{s}-{a}.npz'
        prior = checked(OLD / 'receipts' / file)
        current = checked(raw / file)
        assert set(current) - extra == set(prior) and not extra.intersection(prior)
        assert prior['rows'].shape == (2048, 7) and prior['trace'].shape == (7,)
        for name, array in prior.items():
            assert array.dtype == current[name].dtype
            np.testing.assert_array_equal(array, current[name], err_msg=file + ' ' + name)
        for i, p in enumerate(SOURCES):
            for step in (1024, 2048):
                x = prior[f'p{step}_{i}']
                assert x.shape == (48, 4 if a in 'UB' else 5) and np.isfinite(x).all()
            data[m, s, a, p] = (current[f'sums{i}'], current[f'maxima{i}'],
                                 current[f'groups{i}'], prior[f'p2048_{i}'][:, 0])
    print('Verified 72 archived training and evaluation replays, both checkpoints, all panels.')
    return data


def gram(matrix, order):
    x = matrix[:, :matrix.shape[1] - order + 1].copy()
    for j in range(1, order):
        x *= VOCAB
        x += matrix[:, j:j + x.shape[1]]
    return x


def count_reference():
    # Sorted occurrence ranges count matching continuations. Unique occurrence
    # ranges independently count types in each context.
    train = np.vstack([np.load(ROOT.parent / 'xradial-scale-v1' / f'{name}fit.npy')
                       for name in ('news', 'med')]).astype(np.int64)
    assert train.shape == (32768, 151)
    panel = np.vstack([np.load(OLD / (p.lower() + '.npy')) for p in SOURCES]).astype(np.int64)
    assert panel.shape == (3 * 1536, 151)
    mass = np.bincount(train[:, 1:].ravel(), minlength=VOCAB) + .5
    prob = (mass / mass.sum())[panel[:, 1:]]
    for order in (2, 3):
        occurrences = np.sort(gram(train, order).ravel())
        distinct = occurrences[np.r_[True, occurrences[1:] != occurrences[:-1]]]
        target = gram(panel, order)
        lower = target - target % VOCAB
        higher = lower + VOCAB
        n = occurrences.searchsorted(higher) - occurrences.searchsorted(lower)
        types = distinct.searchsorted(higher) - distinct.searchsorted(lower)
        observed = occurrences.searchsorted(target + 1) - occurrences.searchsorted(target)
        backoff = prob[:, order-2:]
        known = n > 0
        mass = types[known] / (n[known] + types[known])
        backoff[known] = (1 - mass) * (observed[known] / n[known]) + mass * backoff[known]
    loss = -np.log(prob)
    freq = np.digitize(n, [0, 1, 7, 31], right=True)
    hit = (observed > 0).astype(np.int8)
    bins = np.column_stack((np.full(len(panel), 5), freq))
    hits = np.column_stack((np.full(len(panel), 2), hit))
    vocab = json.loads((ROOT.parent / 'xbyte-neural-v1/stream.json').read_text())['model']['vocab']
    lengths = np.zeros(VOCAB, dtype=int)
    for text, index in vocab.items():
        if index >= 2:
            lengths[index - 2] = len(text)
    assert lengths.min() > 0
    ref = {}
    for i, p in enumerate(SOURCES):
        sel = slice(i * 1536, (i+1) * 1536)
        sizes = lengths[panel[sel, 1:]].sum(axis=1)
        np.testing.assert_array_equal(sizes, np.load(OLD / (p.lower() + 'bytes.npy')))
        costs = loss[sel]
        masks = [(bins[sel] == k) for k in range(6)] + [(hits[sel] == k) for k in range(3)]
        groups = np.array([[mask.sum(), costs[mask].sum()] for mask in masks])
        ref[p] = costs.reshape(48, N).sum(axis=1), groups, int(sizes.sum())
    return ref


def check_sums(rows):
    num, base, neural, mix, d, square, b_gain, n_gain = rows.T
    assert np.all(num >= 0) and np.all(num == np.rint(num))
    assert np.all(rows[num == 0] == 0)
    assert np.all(rows[:, [1, 2, 3, 5]] >= 0)
    np.testing.assert_allclose(base - mix, b_gain, atol=2e-7, rtol=1e-10)
    np.testing.assert_allclose(neural - mix, n_gain, atol=2e-7, rtol=1e-10)
    assert np.all(square * num >= d**2 - 1e-8 * np.maximum(1, d**2))
    assert np.all(b_gain + n_gain >= -1e-7)
    assert np.all(mix <= np.minimum(base, neural) + math.log(2) * num + 1e-7)
    active = num > 0
    # Jensen upper bound and quadratic lower bound for log(1 + d/2), d >= -1.
    assert np.all(d >= -num)
    upper = num[active] * np.log1p(.5 * d[active] / num[active])
    assert np.all(b_gain[active] <= upper + 1e-7)
    assert np.all(b_gain >= .5 * (d - square) - 1e-7)


def aggregates(data, ref):
    for key, (s, peak, group, native) in data.items():
        baseline, strata, _ = ref[key[-1]]
        for x, shape in [(s, (48, 8)), (peak, (48, 4)), (group, (9, 8))]:
            assert x.shape == shape and x.dtype == np.float64 and np.isfinite(x).all()
        np.testing.assert_array_equal(s[:, 0], np.full(48, N))
        np.testing.assert_allclose(s[:, 1], baseline, atol=2e-7, rtol=1e-11)
        np.testing.assert_allclose(group[:, :2], strata, atol=2e-7, rtol=1e-10)
        np.testing.assert_allclose(s[:, 2], native, atol=.005, rtol=0)
        for partition in (group[:6], group[6:]):
            np.testing.assert_allclose(partition.sum(axis=0), s.sum(axis=0), atol=2e-7, rtol=1e-10)
        np.testing.assert_array_equal(group[5], group[8])
        check_sums(s)
        check_sums(group)
        assert np.all(peak + 1e-8 >= s[:, 4:] / N)
        assert np.all(peak[:, 1] <= s[:, 5] + 1e-8)
        # max log gain against counts occurs at max d, where d = neural/count - 1.
        np.testing.assert_allclose(np.log1p(.5 * peak[:, 0]), peak[:, 2], atol=1e-10)
        # min d can be recovered stably from the maximum log gain over the decoder.
        low = 1 / (2 * np.exp(peak[:, 3]) - 1) - 1
        np.testing.assert_allclose(np.maximum(low**2, peak[:, 0]**2), peak[:, 1], atol=1e-9, rtol=1e-10)
        assert np.all(low <= peak[:, 0] + 1e-9)
        for col in (4, 5, 6, 7):
            total = s[:, col].sum()
            top = peak[:, col - 4].max()
            assert total - top <= (N * 48 - 1) * top + 1e-7
    print('Verified count losses, byte totals, block and group identities, moment and maximum constraints for 216 panels.')


def read_table(name, keys, size):
    with (ROOT / name).open(newline='') as f:
        records = list(csv.DictReader(f))
    rows = {tuple(r[k] for k in keys): r for r in records}
    assert len(rows) == size == len(records)
    return rows


def compare(row, **expected):
    for col, val in expected.items():
        np.testing.assert_allclose(float(row[col]), val, atol=1e-12, rtol=1e-11, err_msg=str(row))


def interval(delta, starts, blocks):
    values = np.einsum('ij,jk,ik->i', starts, delta, blocks, optimize=True) / (9 * 48)
    values.sort()
    def at(q):
        index = q * (len(values) - 1)
        i = int(index)
        return values[i] + (index - i) * (values[i+1] - values[i])
    return at(.025 / 48), at(1 - .025 / 48)


def scores(data, ref):
    keys = ('model', 'source', 'arm')
    score = read_table('scores.csv', keys, 24)
    tests = read_table('tests.csv', keys + ('against',), 48)
    rng = np.random.default_rng(48431)
    draws = lambda n: rng.multinomial(n, [1 / n] * n, 60000).astype(float)
    starts = draws(9)
    blocks = {p: draws(48) for p in SOURCES}
    passed = {a: [] for a in ARMS}
    for m, p, a in product(MODELS, SOURCES, ARMS):
        x = np.stack([data[m, seed, a, p][0] for seed in SEEDS])
        total = x.sum(axis=(0, 1))
        count, decoder, mix = total[1:4] / total[0]
        compare(score[m, p, a], count_nll=count, decoder_nll=decoder, mix_nll=mix,
                ppl=math.exp(mix), bpb=total[3] / (9 * ref[p][2] * math.log(2)))
        for against, k in [('counts', 1), ('decoder', 2)]:
            delta = (x[:, :, k] - x[:, :, 3]) / N
            row = tests[m, p, a, against]
            lo, hi = interval(delta, starts, blocks[p])
            compare(row, saving=delta.mean(), lo=lo, hi=hi)
            wins = int(np.count_nonzero(delta.sum(axis=1) > 0))
            decision = bool(lo > 0 and wins >= 8)
            assert int(row['wins']) == wins and row['passed'] == str(decision), row
            passed[a].append(decision)
    print('Verified 24 score summaries, 48 paired savings, adjusted intervals, favorable starts and decisions.')
    print('L joint criterion', all(passed['L']), sum(passed['L']), 'of 12')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    records = verify_replays()
    reference = count_reference()
    aggregates(records, reference)
    scores(records, reference)
