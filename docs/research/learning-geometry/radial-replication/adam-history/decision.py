"""Apply STATS.md to complete tests.csv and margins.csv."""
import csv
import math
import sys

if not __debug__:
    raise RuntimeError('Assertions required')

ARCHS = ('dot','radial')
STEPS=(128,512,1024,2048,4096)
EFFECTS=('ordinary-direct','displaced-direct','ordinary-displaced')
METRICS=('cal','logrank','accuracy')
LABELS=[f'{a}-{t}-{e}' for a in ARCHS for t in STEPS for e in EFFECTS]
def decide(tests, margins):
    rows = {(r['contrast'], r['metric']): r for r in tests}
    index = {(r['contrast'],r['metric'],r['axis'],int(r['index'])):float(r['estimate'])
             for r in margins}
    assert len(rows) == len(tests) == 90 and len(index) == len(margins) == 900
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
    claims={}
    for arch in ARCHS:
        def won(step,control):
            return results[f'{arch}-{step}-{control}-direct'][0]==1
        claims[arch]=dict(primary=won(4096,'ordinary') and won(4096,'displaced'),
                          early_replication=won(128,'ordinary'),
                          early_both=won(128,'ordinary') and won(128,'displaced'))
    claims['both']={k:all(claims[a][k] for a in ARCHS) for k in claims['dot']}
    return results,claims


def self_test():
    tests,margins=[],[]
    for label in LABELS:
        for metric in METRICS:
            key=dict(contrast=label,metric=metric)
            v=.001 if metric!='accuracy' else -.003
            if label=='radial-128-displaced-direct':v=-.002
            tests.append(dict(**key,estimate=v,lo=v,hi=v))
            for axis,n in [('start',6),('order',4)]:
                margins.extend(dict(**key,axis=axis,index=i,estimate=v) for i in range(n))
    out,claims=decide(tests,margins)
    assert claims['both']==dict(primary=True,early_replication=True,early_both=False)
    assert out['dot-4096-ordinary-direct']==(1,-1)
    row=next(r for r in tests if r['contrast']=='dot-4096-displaced-direct' and r['metric']=='logrank')
    row['lo']=0
    assert not decide(tests,margins)[1]['both']['primary']
    row['lo']=.001
    for r in margins:
        if r['axis']=='start' and r['contrast']=='radial-4096-ordinary-direct' and r['metric']!='accuracy':
            r['estimate']*=0 if r['index']==int(r['metric']=='logrank') else 2 if r['index']==2 else 1
    out,claims=decide(tests,margins)
    assert claims['both']['early_replication'] and not claims['both']['primary']
    print('Passed primary and early separation, both controls, common starts and both scorers.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use no arguments or --self-test')
    else:
        with open('tests.csv') as f, open('margins.csv') as g:
            out, claims = decide(list(csv.DictReader(f)), list(csv.DictReader(g)))
        names = {-1:'negative',0:'unresolved',1:'positive'}
        for label,(joint,acc) in out.items():
            print(label,'NLL and log rank',names[joint],'accuracy gain',names[acc])
        for arch, row in claims.items():
            print(arch, row)
