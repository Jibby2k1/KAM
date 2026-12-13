"""Independent audit after identity validation, exact H replay, and scoring."""
from pathlib import Path
import csv
import hashlib
from itertools import combinations, product
import math
import re

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ('dot', 'radial')
SOURCES = ('XSum', 'arXiv')
SEEDS = range(46101, 46110)
ARMS = 'LHETO'
STEPS = (1024, 2048)
BLOCK = 32 * 150
TESTS = ('E-L', 'H-T', 'T-L', 'H-E', 'H-O', 'H-L', 'O-L', 'interaction')
SCHEDULE = dict(L=(False, False), H=(True, True), E=(True, False),
                T=(False, True), O=(True, True))


def receipt(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    fields = Path(str(path) + '.sha256').read_text().split()
    assert len(fields) == 2 and digest == fields[0] and Path(fields[1]).name == path.name, path
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def same(x, y):
    assert x.dtype == y.dtype
    np.testing.assert_array_equal(x, y)


def panel(x, width):
    assert x.shape == (64, width) and np.isfinite(x).all() and np.min(x) >= 0
    hits = x[:, (1, 3)]
    assert np.all(hits <= BLOCK) and np.all(hits == np.rint(hits))


def training(fit, arm):
    for key in ('init', 'head', 'adam', 'boundary'):
        assert fit[key].shape == () and re.fullmatch('[0-9a-f]{64}', fit[key].item())
    assert fit['trace'].shape == (7,) and len(set(fit['trace'])) == 7
    assert all(re.fullmatch('[0-9a-f]{64}', v) for v in fit['trace'])
    for name, width in [('rows', 7), ('track', 4), ('diag', 8)]:
        x = fit[name]
        assert x.shape == (2048, width) and np.isfinite(x).all(), name
    r, d, tr = (fit[k] for k in ['rows', 'diag', 'track'])
    assert 0 < float(fit['offset_norm']) < np.inf
    assert tr.min() >= 0 and tr[0, 0] == 0 and tr[:, 1:3].max() <= 1
    assert r[:, [0, 1, 4, 5]].min() > 0 and np.max(abs(r[:, 3])) <= 1.00001
    assert np.all((0 <= r[:, 2]) & (r[:, 2] <= 1))
    np.testing.assert_allclose(r[:, 6], 0.1, rtol=1e-5)
    switches = np.repeat(SCHEDULE[arm], [256, 1792])
    np.testing.assert_allclose(d[:, 0], switches * .1, atol=0, rtol=1e-5)
    if arm == 'O':
        np.testing.assert_allclose(d[:, 1:3], 0., atol=1e-5)
    else:
        np.testing.assert_allclose(d[:, 1], r[:, 3], atol=1e-5)
        np.testing.assert_allclose(d[:, 2], 1., atol=1e-5)
    # Decomposing the reader into its mean and residual is linear at fixed states.
    np.testing.assert_allclose(d[:, 3], d[:, 4] + d[:, 7], atol=1e-5, rtol=1e-5)


def audit():
    paths = {f'{m}-{s}-{a}.npz' for m, s, a in product(MODELS, SEEDS, ARMS)}
    assert {p.name for p in (HERE / 'receipts').glob('*.npz')} == paths
    expected_h = {name for name in paths if name.endswith('-H.npz')}
    assert {p.name for p in (HERE / 'exact').glob('*.npz')} == expected_h
    panels = {}
    ids = {}
    for m, s in product(MODELS, SEEDS):
        fits = {a: receipt(HERE / 'receipts' / f'{m}-{s}-{a}.npz') for a in ARMS}
        for a, prior in [('L', 'xpiecegate-v1'), ('H', 'xpiecehandoff-v1')]:
            old = receipt(HERE.parent / prior / 'receipts' / f'{m}-{s}-{a}.npz')
            for k, v in old.items():
                same(v, fits[a][k])
        h = receipt(HERE / 'exact' / f'{m}-{s}-H.npz')
        for k in ('trace', 'init', 'head', 'rows', 'adam', 'boundary', 'offset_norm', 'track', 'diag'):
            if k in h:
                same(h[k], fits['H'][k])
        for a, f in fits.items():
            training(f, a)
            key = (f['init'].item(), f['head'].item(), f['trace'][0])
            assert ids.setdefault(s, key) == key
            same(f['rows'][0,:6], fits['L']['rows'][0,:6])
            if a != 'O': same(f['rows'][0], fits['L']['rows'][0])
            same(f['track'][0], fits['L']['track'][0])
            for step, i in product(STEPS, range(2)):
                pk = f'p{step}_{i}'
                x = f[pk]
                panel(x, 6 if a == 'H' else 5)
                if a == 'H':
                    panel(h[pk], 5)
                    same(h[pk][:, [0, 2, 3, 4]], x[:, [5, 2, 3, 4]])
                    x = h[pk]
                panels[m, s, a, step, SOURCES[i]] = x
        for x, y in combinations(ARMS, 2):
            paired = {x, y} in ({'H', 'E'}, {'L', 'T'})
            u, v = fits[x], fits[y]
            for k in ['adam', 'boundary']:
                assert (u[k].item() == v[k].item()) == paired, (m, s, x, y, k)
            for k, n in [('track', 256), ('rows', 256), ('trace', 3), ('diag', 256)]:
                assert np.array_equal(u[k][:n], v[k][:n]) == paired, (m, s, x, y, k)
            assert np.all(u['trace'][3:] != v['trace'][3:])
    assert all(len(set(z)) == len(SEEDS) for z in zip(*ids.values()))
    print('Verified 90 fits, 36 prior anchors, 18 exact H replays, 36 paired decoder/reader/Adam histories, all schedules and gradient constraints.')
    return panels


def table(filename, keys, n):
    with (HERE / filename).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    results = {tuple(r[k] for k in keys): r for r in rows}
    assert n == len(rows) == len(results)
    return results


def numerical(row, **expected):
    for k, x in expected.items():
        np.testing.assert_allclose(float(row[k]), x, rtol=1e-11, atol=1e-12, err_msg=str(row))


def scores(data):
    rows = table('scores.csv', ('model', 'source', 'arm', 'step'), 40)
    loss = {}
    for m, p, a, step in product(MODELS, SOURCES, ARMS, STEPS):
        x = np.stack([data[m, s, a, step, p] for s in SEEDS])
        nll, acc, _, marker, zero = x.sum(axis=(0, 1)) / (9 * 2048 * 150)
        numerical(rows[m, p, a, str(step)], nll=nll, ppl=math.exp(nll),
                  accuracy=acc, marker=marker, zero=zero)
        if step == 2048:
            loss[m, p, a] = x[:, :, 0]
    print('Verified 40 exact-gate score rows including replayed H top-one accuracy.')
    return loss


def interval(delta, starts, blocks):
    draws = np.einsum('ij,jk,ik->i', starts, delta, blocks, optimize=True) / (9 * 64)
    draws.sort()
    def percentile(q):
        idx = q * (len(draws) - 1)
        j = math.floor(idx)
        return draws[j] + (idx - j) * (draws[j+1] - draws[j])
    return percentile(.025 / 32), percentile(1 - .025 / 32)


def effects(loss):
    rows = table('tests.csv', ('model', 'source', 'contrast'), 32)
    rng = np.random.default_rng(48401)
    def draws(n):
        return rng.multinomial(n, [1/n] * n, 60000).astype(float)
    starts = draws(9)
    blocks = {p: draws(64) for p in SOURCES}
    passed = {k: [] for k in TESTS}
    for m, p, k in product(MODELS, SOURCES, TESTS):
        terms = {'H': 1, 'E': -1, 'T': -1, 'L': 1} if k == 'interaction' else {k[0]: 1, k[2]: -1}
        delta = sum(sign * loss[m, p, a] for a, sign in terms.items()) / BLOCK
        lo, hi = interval(delta, starts, blocks[p])
        row = rows[m, p, k]
        numerical(row, cost=delta.mean(), lo=lo, hi=hi)
        wins = int(sum(delta.sum(axis=1) > 0))
        decision = bool(wins >= 8 and lo > 0)
        assert int(row['wins']) == wins and row['passed'] == str(decision), row
        passed[k].append(decision)
    print('Verified 32 contrasts, crossed intervals, win counts and gates.')
    for label, ks in [('Early', ['E-L', 'H-T']), ('Late', ['T-L', 'H-E']), ('Direction', ['H-O'])]:
        print(label, 'shared cost', all(all(passed[k]) for k in ks))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    effects(scores(audit()))
