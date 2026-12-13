"""Independent validation of fixed-temperature shifts and leave-group-out extrema.

Run with --self-test for synthetic data only. With no arguments, verify the
receipts via replay and compare each existing diagnostic CSV. Print pooled
integer certificate counts. No data or files are written. Summaries permit
auditing counts and inequalities but cannot identify individual certified
tokens, recover exact equality of distributions or repeat logit tests.
"""
import csv
import json
import sys
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('Enable assertions.')

FIELDS = ('span absolute loss_change forward flips original reverse span2 centered '
          'envelope positive_centered improved certified offset_by_KL either_certificate').split()
TOKENS = 150
EVENTS = [4, 10, 11, 12, 13, 14]
CONTEXT = ('local', 'full')
ARCH = ('dot', 'radial')


def shift(x):
    """x contains per-document means across the 150 targets, never raw logits."""
    assert x.ndim == 3 and x.shape[2] == 15 and np.isfinite(x).all()
    span, absolute, change, forward, _, original, reverse, span2, centered, envelope = x.T[:10]
    eps = 1e-9
    assert np.all(np.minimum(forward, reverse) >= -eps)
    assert np.all(np.abs(change) <= absolute+eps) and np.all(absolute <= span+eps)
    assert np.all(original >= -eps) and np.all(original+change >= -eps)
    assert np.all(span**2 <= span2+eps) and np.all(forward <= span2/8+eps)
    assert np.all(forward+reverse <= envelope+eps)
    assert np.all(envelope <= np.minimum(span, span2/4)+eps)
    np.testing.assert_allclose(forward-centered, change, atol=eps, rtol=0)
    rates = x[..., EVENTS]
    k = np.rint(rates*TOKENS).astype(np.int64)
    np.testing.assert_allclose(k/TOKENS, rates, atol=1e-13, rtol=0)
    assert np.all((0 <= k) & (k <= TOKENS))
    _, positive, improved, cert, offset, either = k.T
    assert np.all(cert <= either) and np.all(either <= improved)
    # A strict tie or a positive centered shift within the loss tolerance
    # need not be counted as an improvement or an offset.
    assert np.all(improved+offset <= positive)
    means = x.mean(axis=0).mean(axis=0)
    totals = k.sum(axis=(0, 1))
    denom = TOKENS*x.shape[0]*x.shape[1]
    means[EVENTS] = totals/denom
    _, p, i, c, o, e = map(int, totals)
    counts = dict(targets=denom, positive=p, improved=i, envelope=c, either=e,
                  extra=e-c, improved_without_certificate=i-e,
                  offset=o, positive_neutral=p-i-o)
    return means, counts


def stability(main, roster):
    n = len(roster)
    assert main.shape == (6, 4, 2, 2, 2, 3, n, 5)
    # Average starts/orders before subtraction. Flatten as two successive
    # groups of plain, SS-C, CC-C at two and four passes.
    m = main.mean(axis=(0, 1)).reshape(2, 2, 6, n, 5)
    w = np.array([[0,-1,1,0,0,0], [1,-1,0,0,0,0], [0,0,0,0,-1,1],
                  [0,0,0,1,-1,0], [0,1,-1,0,-1,1]])
    labels = ['2-clamp','2-plain','4-clamp','4-plain','change']
    docs = {}
    for c, a in np.ndindex(2, 2):
        for metric, col in [('cal', 1), ('logrank', 3)]:
            for label, values in zip(labels, w @ m[c, a, :, :, col]):
                docs[f'{CONTEXT[c]}-{ARCH[a]}-{label}', metric] = values
    result = {}
    for field in ('month', 'wg'):
        groups = {}
        for row in roster:
            groups.setdefault(row[field], len(groups))
        ids = [groups[row[field]] for row in roster]
        size = np.bincount(ids)
        assert 100 <= len(groups) <= n
        for key, values in docs.items():
            removed = np.bincount(ids, weights=values)
            keep = (values.sum()-removed)/(n-size)
            result[key+(field,)] = (len(groups), keep.min(), keep.max())
    assert len(result) == 80
    return result


def compare(rows, expected, keys, fields):
    remaining = dict(expected)
    assert rows.fieldnames == keys+fields
    for row in rows:
        key = tuple(row[k] for k in keys)
        assert key in remaining and None not in row, key
        target = remaining.pop(key)
        observed = np.array([float(row[k]) for k in fields])
        np.testing.assert_allclose(observed, target, atol=2e-12, rtol=2e-12, err_msg=str(key))
        if fields == FIELDS:
            # Compare event counts exactly after undoing the CSV averaging.
            total = TOKENS*24*1024
            np.testing.assert_array_equal(np.rint(observed[EVENTS]*total),
                                          np.rint(target[EVENTS]*total))
    assert not remaining


def audit():
    import replay
    main = replay.load()
    roster = json.loads(Path('intake/roster.private').read_text())
    assert len(roster) == 1024
    bounds = stability(main, roster)
    means, counts = {}, {}
    for c, a in np.ndindex(2, 2):
        arrays = {2: [], 4: []}
        for s, o in np.ndindex(6, 4):
            with replay.read(replay.path(48*c+24*a+6*o+s, 'ss')) as z:
                for b in arrays:
                    arrays[b].append(z[f'sensitivity{1024*b}'])
        for b, cells in arrays.items():
            key = CONTEXT[c], ARCH[a], str(b)
            x = np.stack(cells)
            assert x.shape == (24, 1024, 15)
            means[key], counts[key] = shift(x)
    for name, expected, keys, fields in [
        ('shift.csv', means, ['context','arch','passes'], FIELDS),
        ('stability.csv', bounds, ['contrast','metric','remove'], ['group_count','min','max'])
    ]:
        if Path(name).exists():
            with open(name, newline='') as f:
                compare(csv.DictReader(f), expected, keys, fields)
            print(name, 'verified', len(expected), 'rows')
        else:
            print(name, 'absent, recomputed only')
    for key, values in counts.items():
        print(*key, json.dumps(values, sort_keys=True))
    return means, bounds, counts


def self_test():
    import io
    from infer import contrasts
    rng = np.random.default_rng(72)
    n = 287
    roster = [dict(month=i % 103, wg=i % 121) for i in range(n)]
    main = rng.random((6,4,2,2,2,3,n,5))*.1+[5.,4.,.1,2.,.4]
    actual = stability(main, roster)
    keys, d = contrasts(main)
    docs = d.mean((1,2))
    for field in ('month','wg'):
        ids = np.array([r[field] for r in roster])
        groups = np.unique(ids)
        vals = np.stack([docs[:, ids != g].mean(1) for g in groups])
        for j, key in enumerate(keys):
            np.testing.assert_allclose(actual[key+(field,)],
                                       [len(groups), vals[:,j].min(), vals[:,j].max()],
                                       atol=1e-13, rtol=0)
    # Binary vocabulary with equal base probabilities. Exact ties, shifts
    # below threshold, positive ties in loss, and strict gains of both kinds.
    v = np.array([0., 1e-10, .5, 2.5, 6., -1.])
    p = np.full_like(v, .5)
    q = 1/(1+np.exp(-v))
    change = np.log(p/q)
    forward = .5*(change+np.log(.5/(1-q)))
    reverse = -q*change-(1-q)*np.log(.5/(1-q))
    centered = v/2
    envelope = v*np.tanh(v/4)
    eps = 1e-9
    data = np.stack([abs(v),abs(change),change,forward,v<0,-np.log(p),reverse,v*v,
                     centered,envelope,centered>eps,change< -eps,centered>envelope+eps,
                     (centered>eps)&(change>eps),centered>np.minimum(envelope,v*v/8)+eps],1)
    x = np.broadcast_to(data,(24,6,15)).copy()
    assert shift(x[:, :2])[1]['positive'] == 0
    assert shift(x)[1]['extra'] == 24*TOKENS
    assert shift(x)[1]['improved_without_certificate'] == 24*TOKENS
    # A three-class perturbation leaves target mass unchanged while
    # redistributing probability among the other two classes.
    u = np.array([.4, .3, .3])
    def three_class(new):
        gap = np.log(u/new)
        fwd, rev = u @ gap, -new @ gap
        span = np.ptp(gap)
        assert fwd-gap[0] > eps and fwd-gap[0] < min(span*np.tanh(span/4),span**2/8)
        return [span,abs(gap[0]),gap[0],fwd,float(u.argmax()!=new.argmax()),-np.log(u[0]),
                rev,span**2,fwd-gap[0],span*np.tanh(span/4),1.,0.,0.,float(gap[0]>eps),0.]
    x[:, 0] = three_class(np.array([.39, .51, .10]))
    x[:, 1] = three_class(np.array([.4, .5, .1]))
    assert shift(x)[1]['offset'] == 24*TOKENS
    assert shift(x)[1]['positive_neutral'] == 24*TOKENS
    x = np.broadcast_to(x.mean(1,keepdims=True),(24,1024,15))
    means, counts = shift(x)
    np.testing.assert_allclose(x.mean((0,1)), means, rtol=2e-12, atol=2e-12)
    f = io.StringIO()
    w = csv.writer(f)
    w.writerow(['context']+FIELDS)
    w.writerow(['local', *x.mean((0,1))])
    f.seek(0)
    compare(csv.DictReader(f), {('local',):means}, ['context'], FIELDS)
    for col, val in [(12,1.), (14,1.), (11,.123), (13,1.), (8,0.)]:
        bad = x[:1,:1].copy()
        bad[...,col] = val
        try:
            shift(bad)
        except AssertionError:
            continue
        raise AssertionError('Corruption undetected')
    print('Synthetic stability, CSV, ties, certificate counts and corruption checks passed.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Expected no arguments or --self-test')
    else:
        audit()
