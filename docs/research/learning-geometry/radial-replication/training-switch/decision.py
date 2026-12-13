"""Apply STATS.md to complete tests.csv and margins.csv."""
import csv
import math
import sys

if not __debug__:
    raise RuntimeError('Assertions required')

ARCHS = ('dot','radial')
DEPLOYMENTS = ('mix','neural')
EFFECTS = ('DO-OO','DD-OD','OD-OO','DD-DO','interaction')
METRICS = ('cal','logrank','accuracy')
LABELS = [f'{a}-{d}-{e}' for a in ARCHS for d in DEPLOYMENTS for e in EFFECTS]


def decide(tests, margins):
    rows = {(r['contrast'], r['metric']): r for r in tests}
    index = {(r['contrast'],r['metric'],r['axis'],int(r['index'])):float(r['estimate'])
             for r in margins}
    assert len(rows) == len(tests) == 60 and len(index) == len(margins) == 600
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
    for dep in DEPLOYMENTS:
        for arch in ARCHS:
            key = arch+'-'+dep
            def check(effect):
                return results[key+'-'+effect][0]
            claims[key] = dict(early_harm=check('DO-OO')==check('DD-OD')==1,
                               late_harm=check('OD-OO')==check('DD-DO')==1,
                               superadditive=check('interaction')==1,
                               subadditive=check('interaction')==-1)
        claims['both-'+dep] = {k:all(claims[a+'-'+dep][k] for a in ARCHS)
                               for k in claims['dot-'+dep]}
    return results,claims


def self_test():
    tests, margins = [], []
    for label in LABELS:
        for m in METRICS:
            effect = -.002 if label.endswith('-interaction') else .001
            if label=='dot-neural-DD-OD' or (label=='radial-mix-DO-OO' and m=='accuracy'):
                effect = -.003
            key = dict(contrast=label,metric=m)
            tests.append(dict(**key,estimate=effect,lo=effect,hi=effect))
            for axis,n in [('start',6),('order',4)]:
                for i in range(n):
                    margins.append(dict(**key,axis=axis,index=i,estimate=effect))
    out,claims = decide(tests,margins)
    assert claims['both-mix']['early_harm'] and not claims['both-neural']['early_harm']
    assert claims['both-neural']['late_harm'] and claims['both-mix']['subadditive']
    assert out['radial-mix-DO-OO']==(1,-1)
    for r in margins:
        if r['contrast']=='dot-mix-DD-DO' and r['axis']=='start' and r['metric']!='accuracy':
            first = int(r['metric']=='logrank')
            r['estimate'] *= 0 if r['index']==first else 2 if r['index']==2 else 1
    out,claims = decide(tests,margins)
    assert out['dot-mix-DD-DO']==(0,1) and not claims['both-mix']['late_harm']
    tests[0]['lo'] = 0.
    assert decide(tests,margins)[0]['dot-mix-DO-OO']==(0,1)
    print('Factorial gates, interaction, common starts and interval checks passed.')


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
            print(label,'NLL and log rank',names[joint],'top-one cost',names[acc])
        for arch, row in claims.items():
            print(arch, row)
