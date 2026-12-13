"""Apply STATS.md to complete tests.csv and margins.csv."""
import csv
import math
import sys

if not __debug__:
    raise RuntimeError('Assertions required')

ARCHS = ('dot','radial')
EFFECTS=[s+'-'+e for s in ('p0','p1','pooled','change') for e in ('M','V','A','MminusV','MV')]
EFFECTS.extend(['pooled-M0','pooled-M1','pooled-V0','pooled-V1'])
METRICS=('cal','logrank','accuracy')
LABELS=[a+'-'+e for a in ARCHS for e in EFFECTS]


def decide(tests, margins):
    rows = {(r['contrast'], r['metric']): r for r in tests}
    index = {(r['contrast'],r['metric'],r['axis'],int(r['index'])):float(r['estimate'])
             for r in margins}
    assert len(rows) == len(tests) == 144 and len(index) == len(margins) == 1440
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
        def sign(term):
            return results[arch+'-'+term][0]
        def larger(stratum,moment):
            expected=1 if moment=='M' else -1
            return (sign(stratum+'-A')==1 and sign(stratum+'-'+moment)==1
                    and sign(stratum+'-MminusV')==expected)
        claims[arch]=dict(
            joint_positive=sign('pooled-A')==1,
            first_larger=larger('pooled','M'),
            second_larger=larger('pooled','V'),
            first_both_parameters=all(larger(s,'M') for s in ('p0','p1')),
            second_both_parameters=all(larger(s,'V') for s in ('p0','p1')),
            first_both_backgrounds=sign('pooled-M0')==sign('pooled-M1')==1,
            second_both_backgrounds=sign('pooled-V0')==sign('pooled-V1')==1,
            interaction_positive=sign('pooled-MV')==1,
            interaction_negative=sign('pooled-MV')==-1,
            comparison_increases=sign('change-MminusV')==1,
            comparison_decreases=sign('change-MminusV')==-1)
    claims['both']={k:all(claims[a][k] for a in ARCHS) for k in claims['dot']}
    return results,claims


def self_test():
    def fixture(winner):
        tests,margins=[],[]
        for label in LABELS:
            for m in METRICS:
                v=.002
                if label.endswith('-MminusV') and winner=='V':v=-v
                if m=='accuracy':v=-v
                key=dict(contrast=label,metric=m)
                tests.append(dict(**key,estimate=v,lo=v,hi=v))
                for axis,n in [('start',6),('order',4)]:
                    margins.extend(dict(**key,axis=axis,index=i,estimate=v) for i in range(n))
        return tests,margins
    tests,margins=fixture('V')
    out,claims=decide(tests,margins)
    assert claims['both']['second_larger'] and not claims['both']['first_larger']
    assert out['dot-pooled-MminusV']==(-1,1)
    for name in ['A','M','MminusV']:
        tests,margins=fixture('M')
        assert decide(tests,margins)[1]['both']['first_larger']
        for r in tests:
            if r['contrast']=='dot-pooled-'+name and r['metric']=='cal':r['lo']=0.
        assert not decide(tests,margins)[1]['both']['first_larger']
    tests,margins=fixture('M')
    for r in margins:
        if r['axis']=='start' and r['contrast']=='radial-pooled-MminusV' and r['metric']!='accuracy':
            r['estimate']*=0 if r['index']==int(r['metric']=='logrank') else 2 if r['index']==2 else 1
    assert not decide(tests,margins)[1]['both']['first_larger']
    print('Passed both winner directions, independent accuracy, three required gates, common starts and both scorers.')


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
