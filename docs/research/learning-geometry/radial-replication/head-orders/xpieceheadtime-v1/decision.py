"""Apply STATS.md to complete tests.csv and margins.csv."""
import csv
import math
import sys

if not __debug__:
    raise RuntimeError('Assertions required')

ARCHS = ('dot','radial')
STEPS = (0,32,128,512,1024,1536,2048)
EFFECTS = [f'now-{t}' for t in STEPS[:-1]]+[f'final-{t}' for t in STEPS]+['final-32-minus-0']
METRICS = ('cal','logrank')
LABELS = [f'{a}-{l}-{e}' for a in ARCHS for l in (1,2) for e in EFFECTS]


def decide(tests, margins):
    rows = {(r['contrast'], r['metric']): r for r in tests}
    index = {(r['contrast'],r['metric'],r['axis'],int(r['index'])):float(r['estimate'])
             for r in margins}
    assert len(rows) == len(tests) == 112 and len(index) == len(margins) == 1120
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
    for arch in ARCHS:
        final = results[arch+'-2-final-32']==1
        extra = results[arch+'-2-final-32-minus-0']==1
        claims[arch] = dict(selected_at_32=final,above_initial=extra,primary=final and extra)
    claims['both'] = {k:all(claims[a][k] for a in ARCHS) for k in claims['dot']}
    return results,claims


def self_test():
    tests,margins = [],[]
    for label in LABELS:
        for metric in METRICS:
            effect = -.002 if label.endswith('now-0') else .001
            key = dict(contrast=label,metric=metric)
            tests.append(dict(**key,estimate=effect,lo=effect,hi=effect))
            for axis,n in [('start',6),('order',4)]:
                for i in range(n):
                    margins.append(dict(**key,axis=axis,index=i,estimate=effect))
    out,claims = decide(tests,margins)
    assert claims['both']['primary'] and out['dot-2-now-0']==-1
    for row in tests:
        if row['contrast']=='radial-2-final-32-minus-0' and row['metric']=='logrank':
            row['lo']=0.
    out,claims = decide(tests,margins)
    assert claims['both']['selected_at_32'] and not claims['both']['primary']
    # Each metric has five positive starts but only four common starts.
    for r in margins:
        if r['contrast']=='dot-2-final-32' and r['axis']=='start':
            first = int(r['metric']=='logrank')
            r['estimate'] *= 0 if r['index']==first else 2 if r['index']==2 else 1
    out,claims = decide(tests,margins)
    assert not claims['both']['selected_at_32'] and not claims['dot']['primary']
    print('Strict bounds, common starts, both scorer and initialization gates passed.')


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
