"""Postcollection CPU audit. Run with assertions enabled after scoring."""
from pathlib import Path
from itertools import product
from hashlib import sha256
import csv
import math
import json
import re

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'xpieceoutside-v1'
SOURCES = ('XSum', 'arXiv', 'C4')
MODELS = ('dot', 'radial')
SEEDS = range(46101, 46110)
TRAIN = 'LRZVF'
ARMS = ['C', 'L', 'A', 'Half', 'Static', 'Gate', 'Alt', 'F', 'Fstatic', 'R', 'Z', 'V']
TESTS = list(product(['R', 'Z'], ['Static', 'Gate', 'Half', 'Fstatic', 'Alt'])) + [('Gate','Static')]
N = 2046


def load(path):
    digest, name = Path(str(path) + '.sha256').read_text().split()
    assert Path(name).name == path.name and sha256(path.read_bytes()).hexdigest() == digest, path
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def manifests():
    assert (ROOT/'RUN.sha256').read_bytes() == (ROOT/'receipts/RUN.sha256').read_bytes()
    for record in (ROOT/'RUN.sha256').read_text().splitlines():
        checksum, name = record.split()
        if name.startswith(('newsfit','medfit')):
            base = ROOT.parent / ('xpiecelearn-v1' if '-span' in name else 'xradial-scale-v1')
        elif name.startswith(('xsum','arxiv','c4')):
            base = OLD
        else:
            base = ROOT
        assert sha256((base/name).read_bytes()).hexdigest() == checksum, name
    labels = np.load(ROOT/'fold.npy')
    assert labels.shape == (32768,)
    np.testing.assert_array_equal(labels, np.load(ROOT.parent/'xpiecefold-v1/fold.npy'))
    for j, source in enumerate(('news','position')):
        docs = json.loads((ROOT.parent/f'xstep-{source}-v1/roster.private').read_text())
        digest = [sha256(('xpiecefold-v1/'+doc).encode()).hexdigest() for _, doc in docs]
        order = np.argsort(digest)
        np.testing.assert_array_equal(labels[16384*j+order], np.arange(16384)%4)
    return labels


def context_reference(fit, x):
    """Independent smoothing via sorted occurrences and distinct continuations."""
    y = x[:,1:]
    prior = np.bincount(fit[:,1:].ravel(), minlength=N).astype(float) + .5
    q = np.stack([(prior/prior.sum())[y]] * 2)
    for depth in (1, 2):
        def prefix(w):
            return w[:,:-1] if depth == 1 else w[:, :-2] * N + w[:,1:-1]
        corpus = np.sort((prefix(fit)*N + fit[:,depth:]).ravel())
        unique = corpus[np.r_[True, corpus[1:] != corpus[:-1]]]
        left = prefix(x)*N
        pair = left + x[:,depth:]
        total = corpus.searchsorted(left + N) - corpus.searchsorted(left)
        count = corpus.searchsorted(pair + 1) - corpus.searchsorted(pair)
        types = unique.searchsorted(left + N) - unique.searchsorted(left)
        for b, scale in enumerate((1, 2)):
            base = q[b, :, depth-1:]
            nonempty = total > 0
            smooth = scale*types[nonempty]
            base[nonempty] = ((count[nonempty]+smooth*base[nonempty]) /
                              (total[nonempty]+smooth))
    return -np.log(q)


def references():
    fit = np.vstack([np.load(ROOT.parent/'xradial-scale-v1'/(s+'fit.npy'))
                     for s in ('news','med')]).astype(np.int64)
    x = np.vstack([np.load(OLD/(s.lower()+'.npy')) for s in SOURCES] +
                  [np.load(ROOT/'dev.npy')[:32]]).astype(np.int64)
    assert fit.shape == (32768,151) and x.shape == (4640,151)
    nll = context_reference(fit, x)
    return nll[:, :-32].reshape(2, 3, 48, 4800).mean(-1), nll[0, -32:].mean()


def check_train(fits, prior, init_ids):
    for k in ('init','head','rows','trace'):
        np.testing.assert_array_equal(fits['L'][k], prior[k])
    for a, r in fits.items():
        assert r['trace'].shape == (7,) and len(set(r['trace'])) == 7
        assert all(re.fullmatch('[0-9a-f]{64}', v) for v in r['trace'])
        assert r['head'] == prior['head']
        for field in ('init','trace'):
            item = r[field] if field == 'init' else r[field][0]
            anchor = fits['Z' if a in 'ZV' else 'L'][field]
            assert item == (anchor if field == 'init' else anchor[0])
        x = r['rows']
        assert x.shape == (2048,7) and np.isfinite(x).all()
        assert x[:,[0,1,5]].min() > 0 and x[1:,4].min() > 0
        assert (abs(x[:,3]) <= 1.00001).all() and np.all((0 <= x[:,2]) & (x[:,2] <= 1))
        np.testing.assert_allclose(x[1:,6], .1, rtol=1e-5)
        if a in 'ZV':
            np.testing.assert_array_equal(x[0,[3,4,6]], np.zeros(3))
        else:
            np.testing.assert_allclose(x[0,6], .1, rtol=1e-5)
        if a != 'F':
            np.testing.assert_array_equal(x[0,[1,2,5]], fits['L']['rows'][0,[1,2,5]])
    assert fits['L']['init'] != fits['Z']['init']
    np.testing.assert_allclose(fits['V']['rows'][0,0], math.log(N), atol=1e-5)
    for i in range(1,7):
        assert len({r['trace'][i] for r in fits.values()}) == 5
    ids = tuple(fits[a]['init'].item() for a in ('L','Z')) + (prior['head'].item(),)
    if init_ids is not None:
        assert ids == init_ids
    return ids


def check_mix(r):
    coef = r['coef']
    assert coef.shape == (15,) and np.isfinite(coef).all()
    assert np.all((coef[:2] >= 0) & (coef[:2] <= 1)) and np.all(coef[6:10] > 0)
    assert 0 <= coef[4] <= 1 and np.all((0 <= coef[2:4]) & (coef[2:4] <= np.log(N)+1e-10))
    for i in range(3):
        v = r['panel'+str(i)]
        assert v.shape == (48,7) and np.isfinite(v).all() and v.min() >= 0
        for base, mix, weight in [(0,3,.5),(0,4,coef[0]),(2,6,coef[1])]:
            assert np.all(v[:,mix] <= (1-weight)*v[:,base] + weight*v[:,1] + 1e-10)
            if weight < 1:
                assert np.all(v[:,mix] <= v[:,base]-math.log1p(-weight)+1e-10)
            if weight > 0:
                assert np.all(v[:,mix] <= v[:,1]-math.log(weight)+1e-10)


def residual(x, base):
    assert x.shape[-1] == 4 and np.isfinite(x).all()
    assert np.all(x[...,0] > 0) and np.all(x[...,2:] >= -1e-12)
    reconstructed = x[...,0] + x[...,1] - x[...,2]
    np.testing.assert_allclose(reconstructed, base, atol=1e-10, rtol=0)


def audit():
    labels = manifests()
    assert set(np.unique(labels)) == set(range(4))
    expected = {f'{m}-{s}-{a}.npz' for m,s,a in product(MODELS,SEEDS,TRAIN)}
    assert {p.name for p in (ROOT/'receipts').glob('*.npz')} == expected
    fits, ids = {}, {}
    for m,s in product(MODELS,SEEDS):
        prior = load(OLD/'receipts'/f'{m}-{s}-L.npz')
        z = {a:load(ROOT/'receipts'/f'{m}-{s}-{a}.npz') for a in TRAIN}
        ids[s] = check_train(z, prior, ids.get(s))
        fits[m,s] = z, prior
    assert all(len(set(v)) == 9 for v in zip(*ids.values()))
    print('Verified 90 fits, 18 exact L training replays, 4 folds, paired initialization and output-zero controls.')
    counts, dev = references()
    fixed = {}
    results = {}
    for (m,s), (z, prior) in fits.items():
        for a in ('L','F'):
            check_mix(z[a])
        dev_base = z['Z']['curve0'][0]
        np.testing.assert_allclose(dev_base, dev, atol=1e-6, rtol=0)
        np.testing.assert_allclose(z['Z']['curve0'][1:],0,atol=1e-12)
        for a in ('R','Z'):
            for step in (0,128,512,1024,2048):
                x = z[a][f'curve{step}']
                assert x.shape == (4,)
                residual(x, dev_base)
        for i,p in enumerate(SOURCES):
            pk = 'panel'+str(i)
            l, f = z['L'][pk], z['F'][pk]
            np.testing.assert_allclose(l[:,1], prior[f'p2048_{i}'][:,0]/4800, rtol=0, atol=.005/4800)
            np.testing.assert_allclose(l[:,[0,2]], counts[:,i].T, rtol=0, atol=1e-6)
            np.testing.assert_array_equal(l[:,[0,2]], f[:,[0,2]])
            np.testing.assert_array_equal(fixed.setdefault(i,l[:,[0,2]]), l[:,[0,2]])
            for a in 'RZ':
                assert z[a][pk].shape == (48,4)
                residual(z[a][pk], l[:,0])
            v = z['V'][pk]
            assert v.shape == (48,1) and np.isfinite(v).all() and v.min() >= 0
            mat = np.column_stack([l, f[:,1], f[:,4], z['R'][pk][:,0], z['Z'][pk][:,0], v[:,0]])
            for k, a in enumerate(ARMS):
                results.setdefault((m,p,a), []).append(mat[:,k])
    print('Verified native L losses, both count references, mixture bounds, 180 dev curves and 5,184 centered block identities.')
    return {k:np.stack(v) for k,v in results.items()}


def table(name, keys, n):
    with (ROOT / name).open(newline='') as f:
        lines = list(csv.DictReader(f))
    rows = {tuple(r[k] for k in keys): r for r in lines}
    assert n == len(lines) == len(rows)
    return rows


def compare(row, **values):
    for name, val in values.items():
        np.testing.assert_allclose(float(row[name]),val,rtol=1e-11,atol=1e-12,err_msg=str(row))


def interval(d, starts, blocks):
    vals = np.einsum('ij,jk,ik->i',starts,d,blocks,optimize=True)/(9*48)
    vals.sort()
    def at(q):
        pos = q * (len(vals)-1)
        lo = int(pos)
        return vals[lo]+(pos-lo)*(vals[lo+1]-vals[lo])
    return at(.025/66),at(1-.025/66)


def score(data):
    keys = ('model','source','arm')
    scores = table('scores.csv',keys,72)
    tests = table('tests.csv',keys+('against',),66)
    rng = np.random.default_rng(48541)
    sample = lambda size: rng.multinomial(size,[1/size]*size,100000).astype(float)
    starts = sample(9)
    blocks = {p:sample(48) for p in SOURCES}
    decision = {k:[] for k in ('R','Z','Gate')}
    for k, v in data.items():
        assert v.shape == (9,48)
        compare(scores[k],nll=v.mean(),ppl=math.exp(v.mean()))
    for m,p,(a,b) in product(MODELS,SOURCES,TESTS):
        d = data[m,p,b] - data[m,p,a]
        row = tests[m,p,a,b]
        lo,hi = interval(d,starts,blocks[p])
        wins = int(np.count_nonzero(d.sum(1)>0))
        passed = bool(lo > 0 and wins >= 8)
        compare(row,saving=d.mean(),lo=lo,hi=hi)
        assert int(row['wins']) == wins and row['passed'] == str(passed), row
        decision[a].append(passed)
    print('Verified 72 scores and 66 paired comparisons including adjustment, wins and decision rules.')
    for arm, outcomes in decision.items():
        print(arm,sum(outcomes),'of',len(outcomes),'shared',all(outcomes))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    score(audit())
