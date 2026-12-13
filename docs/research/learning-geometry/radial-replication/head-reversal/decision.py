"""Apply PLAN.md to complete tests.csv and margins.csv."""
import csv
import math
import sys

if not __debug__:
    raise RuntimeError('Assertions required')

ARCHS = ('dot','radial')
from infer import EFFECTS,INTERACTIONS
METRICS = ('cal','logrank')
LABELS = [f'{a}-{l}-{e}' for a in ARCHS for l in (1,2,'layer')
          for e in (EFFECTS if l != 'layer' else INTERACTIONS)]


def decide(tests, margins):
    rows = {(r['contrast'], r['metric']): r for r in tests}
    index = {(r['contrast'],r['metric'],r['axis'],int(r['index'])):float(r['estimate'])
             for r in margins}
    assert len(rows) == len(tests) == 136 and len(index) == len(margins) == 1360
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
    claims={}
    for e in INTERACTIONS:
        for l in (1,2,'layer'):
            a,b=[results[f'{arch}-{l}-{e}'] for arch in ARCHS]
            claims[f'{l}-{e}']=a if a==b else 0
    return results,claims

if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        rows=[dict(contrast=l,metric=m,lo=.002,estimate=.003,hi=.004) for l in LABELS for m in METRICS]
        margins=[dict(**row,axis=ax,index=i) for row in rows for ax,n in [('start',6),('order',4)] for i in range(n)]
        assert decide(rows,margins)[1]['2-odd-gap']==1
        next(r for r in rows if r['contrast']=='dot-2-odd-gap')['lo']=0
        assert decide(rows,margins)[1]['2-odd-gap']==0
        print('Common direction and loss of support passed.')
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
