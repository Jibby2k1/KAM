"""Apply STATS.md to complete tests.csv and margins.csv."""
import csv
import math
import sys

if not __debug__:
    raise RuntimeError('Assertions required')

ARCHS = ('dot','radial')
from infer import VARIANTS,PAIRS
METRICS=('cal','logrank','accuracy')
LABELS=[f'{a}-{VARIANTS[i]}-{VARIANTS[j]}' for a in ARCHS for i,j in PAIRS]
def decide(tests, margins):
    rows = {(r['contrast'], r['metric']): r for r in tests}
    index = {(r['contrast'],r['metric'],r['axis'],int(r['index'])):float(r['estimate'])
             for r in margins}
    assert len(rows) == len(tests) == 36 and len(index) == len(margins) == 360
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
    results = {label:(sign(label, METRICS[:2]), sign(label, METRICS[2:])) for label in LABELS}

    def passed(ix):
        return all(results[LABELS[i+6*j]][0]==1 for i in ix for j in range(2))
    return results,dict(prefix=passed([0,1]),training=passed([2,3]),fixed=passed([4]),sham=passed([5]))

if __name__=='__main__':
    both=[]
    for panel in ('rfc','cordis'):
        with open(panel+'_tests.csv') as f,open(panel+'_margins.csv') as g:
            out,c=decide(list(csv.DictReader(f)),list(csv.DictReader(g)))
        print(panel,out,c)
        both.append(c)
    print('Joint', {k:all(c[k] for c in both) for k in both[0]})
