"""Apply STATS.md to complete tests.csv and margins.csv."""
import csv
import math
import sys

if not __debug__:
    raise RuntimeError('Assertions required')

ARCHS = ('dot','radial')
DEPLOYMENTS = ('dev','fixed')
EFFECTS = ('ordinary-direct','rolled-direct','ordinary-rolled')
METRICS = ('cal','logrank','accuracy')
LABELS = [f'{a}-{d}-{e}' for a in ARCHS for d in DEPLOYMENTS for e in EFFECTS]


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
    claims = {}
    for arch in ARCHS:
        claims[arch] = {dep:all(results[f'{arch}-{dep}-{control}-direct'][0]==1
                               for control in ('ordinary','rolled')) for dep in DEPLOYMENTS}
    claims['both'] = {dep:all(claims[a][dep] for a in ARCHS) for dep in DEPLOYMENTS}
    return results, claims


def self_test():
    tests, margins = [], []
    for label in LABELS:
        for m in METRICS:
            effect = -.002 if label=='dot-fixed-rolled-direct' else .001
            if label=='radial-dev-ordinary-direct' and m=='accuracy':
                effect = -.003
            key = dict(contrast=label,metric=m)
            tests.append(dict(**key,estimate=effect,lo=effect,hi=effect))
            for axis,n in [('start',6),('order',4)]:
                for i in range(n):
                    margins.append(dict(**key,axis=axis,index=i,estimate=effect))
    out,claims = decide(tests,margins)
    assert claims['both']==dict(dev=True,fixed=False)
    assert out['radial-dev-ordinary-direct']==(1,-1)
    assert out['dot-fixed-rolled-direct']==(-1,-1)
    # Five positive starts per metric, but only four in common.
    for r in margins:
        if r['contrast']=='dot-dev-rolled-direct' and r['axis']=='start' and r['metric']!='accuracy':
            first = int(r['metric']=='logrank')
            r['estimate'] *= 0 if r['index']==first else 2 if r['index']==2 else 1
    out,claims = decide(tests,margins)
    assert out['dot-dev-rolled-direct']==(0,1) and not claims['both']['dev']
    tests[0]['lo'] = 0.
    assert decide(tests,margins)[0]['dot-dev-ordinary-direct']==(0,1)
    print('Independent deployment gates, sham requirement, common starts and interval checks passed.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use no arguments or --self-test')
    else:
        passed=True
        for panel in ('rfc','cordis'):
            with open(panel+'_tests.csv') as f,open(panel+'_margins.csv') as g:
                out,claims=decide(list(csv.DictReader(f)),list(csv.DictReader(g)))
            print(panel,out,claims)
            passed &= claims['both']['dev']
        print('Development control passed',passed)
        rows=list(csv.DictReader(open('certificates.csv')))
        for panel in ('rfc','cordis'):
            for a in ARCHS:
                for k in ('vs_fixed','vs_dev'):
                    v=[float(r[k]) for r in rows if r['panel']==panel and r['arch']==a and r['rule']=='direct']
                    assert len(v)==24
                    print('Hindsight comparison',panel,a,k,min(v),sum(v)/24,min(v)>1e-7)
