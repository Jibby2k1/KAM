"""CPU-only audit of training identity, byte denominators and all predeclared tests."""
import csv
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ('dot', 'radial')
SOURCES = ('XSum', 'arXiv', 'C4')
STEPS = (1024, 2048)
ARMS = 'BLSTUM'
SEEDS = range(46101, 46110)
TESTS = ('L-B', 'L-S', 'L-U', 'L-M', 'M-U', 'L-T', 'B-U', 'interaction')
BLOCK = 32 * 150


def load_checked(path):
    fields = Path(str(path) + '.sha256').read_text().split()
    assert len(fields) == 2 and fields[0] == sha256(path.read_bytes()).hexdigest()
    assert Path(fields[1]).name == path.name
    with np.load(path, allow_pickle=False) as item:
        return dict(item)


def denominators():
    manifest = ROOT / 'RUN.sha256'
    assert manifest.read_bytes() == (ROOT / 'receipts' / manifest.name).read_bytes()
    shared = {s.split()[1] for s in (ROOT / 'shared.sha256').read_text().splitlines()}
    for line in manifest.read_text().splitlines():
        checksum, name = line.split()
        if name not in shared:
            assert sha256((ROOT / name).read_bytes()).hexdigest() == checksum, name
    vocab = json.loads((ROOT.parent / 'xbyte-neural-v1/stream.json').read_text())['model']['vocab']
    raw = [None] * 2046
    for token, code in vocab.items():
        if code >= 2:
            raw[code - 2] = bytes(ord(c) - 256 for c in token)
    lengths = np.array([len(token) for token in raw])
    inner = np.array([token.isalpha() for token in raw])
    end = np.array([token.rstrip(b' \n\t\r').isalpha() for token in raw])
    counts = {}
    for panel in SOURCES:
        path = lambda suffix: ROOT / (panel.lower() + suffix + '.npy')
        w, b, span = (np.load(path(k), allow_pickle=False) for k in ('', 'bytes', '-span'))
        assert w.shape == (1536, 151) and 0 <= w.min() and w.max() < len(raw)
        assert b.shape == (1536,) and np.all(b > 0)
        np.testing.assert_array_equal(lengths[w[:, 1:]].sum(axis=1), b)
        counts[panel] = int(b.sum())
        # Count up to four eligible predecessors directly, without using the span generator.
        x = w[:, :-1]
        run = np.ones_like(x)
        eligible = np.ones_like(x, dtype=bool)
        for lag in range(1, 5):
            eligible[:, :lag] = False
            eligible[:, lag:] &= inner[x[:, :-lag]]
            run += eligible
        valid = (run > 1) & (2 * (run - 1) <= np.arange(150)) & end[x]
        np.testing.assert_array_equal(np.where(valid, run, 0), span)
        print(panel, counts[panel], 'target bytes,', int(valid.sum()), 'markers of', valid.size)
    return counts


def verify_training():
    expected = {f'{m}-{s}-{a}.npz' for m, s, a in product(MODELS, SEEDS, ARMS)}
    assert expected == {p.name for p in (ROOT / 'receipts').glob('*.npz')}
    all_panels = {}
    initial = {}
    for model, seed in product(MODELS, SEEDS):
        z = {}
        for arm in ARMS:
            name = f'{model}-{seed}-{arm}.npz'
            fit = load_checked(ROOT / 'receipts' / name)
            z[arm] = fit
            if arm in 'BLST':
                previous = 'xpieceinterf-v1' if arm == 'T' else 'xpiecegate-v1'
                old = load_checked(ROOT.parent / previous / 'receipts' / name)
                for k in ('init', 'head', 'trace', 'rows') + (() if arm == 'B' else ('offset_norm',)):
                    np.testing.assert_array_equal(old[k], fit[k])
            identity = (fit['init'].item(), fit['head'].item())
            assert identity == initial.setdefault(seed, identity)
            assert fit['trace'].shape == (7,) and len(set(fit['trace'])) == 7
            assert all(re.fullmatch('[0-9a-f]{64}', v) for v in (*identity, *fit['trace']))
            if arm in 'BU':
                assert 'offset_norm' not in fit and fit['trace'][0] == identity[0]
            else:
                assert 0 < float(fit['offset_norm']) < np.inf and fit['trace'][0] == z['L']['trace'][0]
            x = fit['rows']
            assert x.shape == (2048, 7) and np.isfinite(x).all()
            assert np.all(x[:, [0, 1, 4, 5]] > 0) and np.max(abs(x[:, 3])) <= 1.00001
            assert np.all((x[:, 2] >= 0) & (x[:, 2] <= 1))
            # This ratio describes the proposed gradient. Only T applies it after step 256.
            np.testing.assert_allclose(x[:, 6], .1, rtol=1e-5)
            ref = 'U' if arm in 'UM' else 'B'
            np.testing.assert_array_equal(x[0], z[ref]['rows'][0])
            for step, i in product(STEPS, range(3)):
                val = fit[f'p{step}_{i}']
                assert val.shape == (48, 4 if arm in 'BU' else 5)
                assert np.isfinite(val).all() and val.min() >= 0
                hits = val[:, [1, 3]]
                assert (hits <= BLOCK).all() and (np.rint(hits) == hits).all()
                all_panels[model, seed, arm, step, SOURCES[i]] = val
        np.testing.assert_array_equal(z['L']['rows'][:256], z['T']['rows'][:256])
        np.testing.assert_array_equal(z['L']['trace'][:3], z['T']['trace'][:3])
        for i in range(3, 7):
            assert len({f['trace'][i] for f in z.values()}) == 6
        assert not np.array_equal(z['U']['rows'][0], z['B']['rows'][0])
    assert all(len(set(col)) == 9 for col in zip(*initial.values()))
    print('Verified 108 fits, 72 archived training trajectories, paired initializations and L/T branch histories.')
    return all_panels


def table(name, keys, size):
    with (ROOT / name).open(newline='') as f:
        rows = list(csv.DictReader(f))
    ix = {tuple(r[k] for k in keys): r for r in rows}
    assert len(rows) == len(ix) == size
    return ix


def compare(row, **expect):
    for k, value in expect.items():
        np.testing.assert_allclose(float(row[k]), value, atol=1e-12, rtol=1e-11, err_msg=str(row))


def scores(data, counts):
    rows = table('scores.csv', ('model', 'source', 'arm', 'step'), 72)
    losses = {}
    for m, p, a, step in product(MODELS, SOURCES, ARMS, STEPS):
        row = rows[m, p, a, str(step)]
        cells = np.stack([data[m, s, a, step, p] for s in SEEDS])
        total = cells.sum(axis=(0, 1))
        nll, accuracy, _, marker, *off = total / (9 * 1536 * 150)
        bpb = total[0] / (9 * counts[p] * math.log(2))
        compare(row, nll=nll, accuracy=accuracy, ppl=math.exp(nll), marker=marker, bpb=bpb)
        if off:
            compare(row, zero=off[0])
        else:
            assert row['zero'] == ''
        if step == 2048:
            losses[m, p, a] = cells[:, :, 0]
    print('Verified 72 score rows, target-byte rates, top-one counts and 48 vector removals.')
    return losses


def interval(deltas, starts, blocks):
    draws = np.einsum('ij,jk,ik->i', starts, deltas, blocks, optimize=True) / (9 * 48)
    draws.sort()
    def at(q):
        position = q * (len(draws) - 1)
        j = int(position)
        return draws[j] + (position - j) * (draws[j + 1] - draws[j])
    return at(.025 / 57), at(1 - .025 / 57)


def tests(loss):
    rng = np.random.default_rng(48413)
    def weights(n):
        return rng.multinomial(n, [1/n] * n, 60000).astype(float)
    starts = weights(9)
    blocks = {panel: weights(48) for panel in SOURCES}
    rows = table('tests.csv', ('model', 'source', 'contrast'), 57)
    decisions = {}
    for (m, p, k), row in rows.items():
        if m == 'radial-vs-dot':
            assert k in ('U', 'M', 'L')
            val = loss['dot', p, k] - loss['radial', p, k]
        else:
            assert m in MODELS and k in TESTS
            if k == 'interaction':
                val = (loss[m, p, 'B'] + loss[m, p, 'M']) - (loss[m, p, 'L'] + loss[m, p, 'U'])
            else:
                val = loss[m, p, k[-1]] - loss[m, p, k[0]]
        d = val / BLOCK
        lo, hi = interval(d, starts, blocks[p])
        compare(row, saving=d.mean(), lo=lo, hi=hi)
        wins = int(np.count_nonzero(d.sum(axis=1) > 0))
        passed = bool(lo > 0 and wins >= 8)
        assert int(row['wins']) == wins and str(passed) == row['passed'], row
        decisions.setdefault(k, []).append(passed)
    print('Verified 57 signed savings, crossed adjusted intervals, start counts and gates.')
    for group in (('L-B', 'L-S'), ('L-U', 'L-M'), ('M-U',), ('L-T',), ('B-U',),
                  ('interaction',), ('U',), ('M',), ('L',)):
        checks = [result for k in group for result in decisions[k]]
        print(' + '.join(group), sum(checks), 'of', len(checks), 'shared', all(checks))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    counts = denominators()
    data = verify_training()
    tests(scores(data, counts))
