"""Apply PLAN.md to complete tests.csv and margins.csv."""
import csv
import math
import sys

if not __debug__:
    raise RuntimeError('Assertions required')

ARCHS = ('dot','radial')
EFFECTS = ('total','direct-insertion','direct-removal','insertion','removal',
           'cc-identity','cs-identity','cc-sham','cs-sham')
WIDTH_EFFECTS = ('insertion','removal','cc-identity','cs-identity')
METRICS = ('cal','logrank')
LABELS = [f'{w}-{a}-{e}' for w in (192,384,'width') for a in ARCHS
          for e in (EFFECTS if w != 'width' else WIDTH_EFFECTS)]


def decide(tests, margins):
    rows = {(r['contrast'], r['metric']): r for r in tests}
    index = {(r['contrast'],r['metric'],r['axis'],int(r['index'])):float(r['estimate'])
             for r in margins}
    assert len(rows) == len(tests) == 88 and len(index) == len(margins) == 880
    for label in LABELS:
        for metric in METRICS:
            r = rows[label,metric]
            lo, estimate, hi = (float(r[k]) for k in ('lo','estimate','hi'))
            assert all(map(math.isfinite,[lo,estimate,hi])) and lo <= hi
            for axis,n in [('start',6),('order',4)]:
                vals = [index[label,metric,axis,i] for i in range(n)]
                assert abs(math.fsum(vals)/n-estimate) <= 1e-12

    def gate(label, metrics, d):
        if 'cal' in metrics and d*float(rows[label,'cal']['estimate']) < .001:
            return False
        if any(d*float(rows[label,m]['lo' if d==1 else 'hi']) <= 0 for m in metrics):
            return False
        def aligned(axis,i):
            return all(d*index[label,m,axis,i] > 0 for m in metrics)
        return all(aligned('order',i) for i in range(4)) and sum(
            aligned('start',i) for i in range(6)) >= 5

    def sign(label, metrics):
        return int(gate(label,metrics,1))-int(gate(label,metrics,-1))
    results = {label:sign(label, METRICS) for label in LABELS}
    claims = {}
    for width in (192,384):
        for arch in ARCHS:
            key = f'{width}-{arch}'
            def check(effect):
                return results[key+'-'+effect]
            improved = all(check(e)==1 for e in ('insertion','cc-identity','cc-sham'))
            signed = improved and check('total')==1
            claims[key] = dict(improved_transfer=improved, signed_insertion=signed,
                               rescue=signed and check('direct-insertion')==-1,
                               reciprocal_portability=signed and check('removal')==1)
    for arch in ARCHS:
        claims['width-'+arch] = dict(
            wider_rescue=claims['384-'+arch]['rescue'] and results['width-'+arch+'-cc-identity']==1,
            larger_insertion=results['width-'+arch+'-insertion']==1)
    for w in ('192','384','width'):
        claims[w] = {k:all(claims[w+'-'+a][k] for a in ARCHS) for k in claims[w+'-dot']}
    claims['overall'] = {k:claims['192'][k] and claims['384'][k] for k in claims['192']}
    return results, claims


def self_test():
    tests, margins = [], []
    for label in LABELS:
        for metric in METRICS:
            effect = -.002 if label.startswith('384-') and label.endswith('direct-insertion') else .001
            key = dict(contrast=label,metric=metric)
            tests.append(dict(**key,estimate=effect,lo=effect,hi=effect))
            for axis,n in [('start',6),('order',4)]:
                for i in range(n):
                    margins.append(dict(**key,axis=axis,index=i,estimate=effect))
    out, claims = decide(tests,margins)
    assert claims['overall']['improved_transfer'] and not claims['overall']['rescue']
    assert claims['width']['wider_rescue'] and claims['384']['rescue']
    # An interval touching zero fails. The 384 result alone cannot prove a width effect.
    for r in tests:
        if r['contrast']=='width-dot-cc-identity' and r['metric']=='logrank':
            r['lo'] = 0.
    out, claims = decide(tests,margins)
    assert not claims['width']['wider_rescue'] and claims['384']['rescue']
    # Five positive starts for each metric, only four in common.
    for r in margins:
        if r['contrast']=='384-radial-cc-sham' and r['axis']=='start':
            first = int(r['metric']=='logrank')
            r['estimate'] *= 0 if r['index']==first else 2 if r['index']==2 else 1
    out, claims = decide(tests,margins)
    assert out['384-radial-cc-sham']==0 and not claims['384']['improved_transfer']
    assert not claims['overall']['improved_transfer'] and claims['192']['improved_transfer']
    print('Shared start, rescue, transfer, width interaction and interval boundary checks passed.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use no arguments or --self-test')
    else:
        with open('tests.csv') as f, open('margins.csv') as g:
            out, claims = decide(list(csv.DictReader(f)), list(csv.DictReader(g)))
        names = {-1:'negative',0:'unresolved',1:'positive'}
        for label, value in out.items():
            print(label, names[value])
        for key, row in claims.items():
            print(key, row)
