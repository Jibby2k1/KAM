"""Apply PLAN.md to complete tests.csv and margins.csv."""
import csv
import math
import sys

if not __debug__:
    raise RuntimeError('Assertions required')

ARCHS = ('dot','radial')
EFFECTS = ('raw-least','raw-most','matched-least','matched-most','sham-least',
           'sham-most','suppress-least','suppress-most','suppress-all','raw-gap',
           'matched-gap','sham-gap','suppress-gap','attenuation','specificity')
INTERACTIONS = ('raw-gap','matched-gap','specificity','suppress-gap')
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
    claims = {}
    for arch in ARCHS:
        for l in (1,2):
            key = f'{arch}-{l}'
            def check(effect):
                return results[key+'-'+effect]
            survives = check('raw-gap')==1 and check('matched-gap')==1
            specific = survives and check('specificity')==1
            claims[key] = dict(persistence=survives,directional_specificity=specific,
                               specific_adverse=specific and check('matched-least')==1,
                               attenuation=check('attenuation')==1,
                               benefit_least=check('suppress-least')==1,
                               benefit_most=check('suppress-most')==1,
                               benefit_joint=check('suppress-all')==1,
                               preferential_benefit=check('suppress-least')==1 and check('suppress-gap')==1)
        claims[arch+'-layer'] = {
            'stronger_second_'+e:results[f'{arch}-layer-{e}']==1 and results[f'{arch}-2-{e}']==1
            for e in INTERACTIONS}
    for l in ('1','2','layer'):
        claims['both-'+l] = {k:all(claims[a+'-'+l][k] for a in ARCHS) for k in claims['dot-'+l]}
    return results, claims


def self_test():
    tests, margins = [], []
    for label in LABELS:
        for metric in METRICS:
            effect = -.002 if label.endswith('suppress-least') else .001
            key = dict(contrast=label,metric=metric)
            tests.append(dict(**key,estimate=effect,lo=effect,hi=effect))
            for axis,n in [('start',6),('order',4)]:
                for i in range(n):
                    margins.append(dict(**key,axis=axis,index=i,estimate=effect))
    out,claims = decide(tests,margins)
    assert claims['both-2']['specific_adverse'] and claims['both-2']['benefit_joint']
    assert not claims['both-2']['preferential_benefit']
    assert claims['both-layer']['stronger_second_matched-gap']
    for r in tests:
        if r['contrast'] in ('dot-layer-matched-gap','radial-2-specificity') and r['metric']=='logrank':
            r['lo'] = 0.
    out,claims = decide(tests,margins)
    assert not claims['both-layer']['stronger_second_matched-gap']
    assert claims['both-2']['persistence'] and not claims['both-2']['directional_specificity']
    # Five positive starts per metric, only four in common.
    for r in margins:
        if r['contrast']=='radial-2-matched-gap' and r['axis']=='start':
            first = int(r['metric']=='logrank')
            r['estimate'] *= 0 if r['index']==first else 2 if r['index']==2 else 1
    out,claims = decide(tests,margins)
    assert out['radial-2-matched-gap']==0 and not claims['both-2']['persistence']
    assert claims['both-2']['attenuation'] and not claims['radial-layer']['stronger_second_matched-gap']
    print('Persistence, suppression, specificity, interval, interaction and common-start gates passed.')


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
