"""Apply PLAN.md to complete tests.csv and margins.csv."""
import csv
import math
import sys

if not __debug__:
    raise RuntimeError('Assertions required')

ARCHS = ('dot','radial')
EFFECTS = ('neural','mixed','count-ss','count-cc','neural-ss','neural-cc','interaction')
METRICS = ('cal','logrank','accuracy')
LABELS = [a+'-'+e for a in ARCHS for e in EFFECTS+('beyond-half',)]


def metrics(label):
    return METRICS[:1] if label.endswith('-beyond-half') else METRICS


def decide(tests, margins, deleted):
    rows = {(r['contrast'], r['metric']): r for r in tests}
    index = {(r['contrast'],r['metric'],r['axis'],int(r['index'])):float(r['estimate'])
             for r in margins}
    assert len(rows) == len(tests) == 44 and len(index) == len(margins) == 440
    for label in LABELS:
        for metric in metrics(label):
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
    journals = {r['journal'] for r in deleted}
    assert len(journals)==6
    omitted = {(r['contrast'],r['metric'],r['journal']):float(r['estimate']) for r in deleted}
    assert len(omitted)==len(deleted)==264 and all(map(math.isfinite,omitted.values()))
    for label in LABELS:
        for metric in metrics(label):
            # With six journals the retained counts sum to five panels.
            retained = {r['journal']:int(r['works']) for r in deleted
                        if r['contrast']==label and r['metric']==metric}
            assert set(retained)==journals and sum(retained.values())==5*1024
            rebuilt = sum(retained[j]*omitted[label,metric,j] for j in journals)/(5*1024)
            assert abs(rebuilt-float(rows[label,metric]['estimate']))<1e-12

    results,stable = {},{}
    for label in LABELS:
        def check(ms):
            if not ms:
                return None,None
            d = sign(label,ms)
            consistent = all(d*omitted[label,m,j]>0 for m in ms for j in journals)
            return d, d if consistent else 0
        joint,sjoint = check(metrics(label)[:2])
        accuracy,saccuracy = check(metrics(label)[2:])
        results[label] = joint,accuracy
        stable[label] = sjoint,saccuracy
    return results,stable,claims(results),claims(stable)


def claims(results):
    out = {}
    for arch in ARCHS:
        def wins(*effects):
            return all(results[arch+'-'+e][0]==1 for e in effects)
        out[arch] = dict(survival=wins('neural','mixed'),
                         mixSS_beats_both=wins('count-ss','neural-ss'),
                         mixCC_beats_both=wins('count-cc','neural-cc'),
                         attenuation=results[arch+'-interaction'][0]==-1,
                         above_half=wins('beyond-half'),
                         below_half=results[arch+'-beyond-half'][0]==-1)
    out['both'] = {k:all(out[a][k] for a in ARCHS) for k in out['dot']}
    out['both']['both_blends_beat_inputs'] = out['both']['mixSS_beats_both'] and out['both']['mixCC_beats_both']
    return out


def self_test():
    tests, margins, deleted = [], [], []
    for label in LABELS:
        for m in metrics(label):
            value = -.002 if label.endswith('interaction') else .001
            key = dict(contrast=label,metric=m)
            tests.append(dict(**key,estimate=value,lo=value,hi=value))
            for axis,n in [('start',6),('order',4)]:
                for i in range(n):
                    margins.append(dict(**key,axis=axis,index=i,estimate=value))
            for j,size in enumerate([33,24,156,114,389,308]):
                deleted.append(dict(**key,journal=j,estimate=value,works=1024-size))
    full,stable,c,d = decide(tests,margins,deleted)
    assert c==d and c['both']['survival'] and c['both']['above_half'] and c['both']['attenuation']
    assert full['dot-beyond-half']==(1,None)
    deleted[0]['estimate'] = -.001
    deleted[1]['estimate'] += .002*deleted[0]['works']/deleted[1]['works']
    full,stable,c,d = decide(tests,margins,deleted)
    assert c['both']['survival'] and not d['both']['survival']
    for r in margins:
        if r['contrast']=='dot-mixed' and r['axis']=='start' and r['metric']!='accuracy':
            first = int(r['metric']=='logrank')
            r['estimate'] *= 0 if r['index']==first else 2 if r['index']==2 else 1
    full,stable,c,d = decide(tests,margins,deleted)
    assert full['dot-mixed']==(0,1) and not c['both']['survival']
    tests[0]['lo'] = 0.
    assert decide(tests,margins,deleted)[0]['dot-neural']==(0,1)
    print('Deletion stability, common starts, interval boundaries and NLL-only tests passed.')


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use --self-test or no arguments')
    else:
        def read(file):
            with open(file+'.csv',newline='') as f:
                return list(csv.DictReader(f))
        result,stable,c,d = decide(read('tests'),read('margins'),read('leave_journal'))
        names = {-1:'negative',0:'unresolved',1:'positive'}
        for label,(primary,acc) in result.items():
            print(label,'NLL only' if acc is None else 'NLL and log rank',names[primary],
                  'stable',bool(stable[label][0]),end='')
            if acc is not None:
                print(' top one',names[acc],'stable',bool(stable[label][1]),end='')
            print()
        for key in c:
            print('pooled',key,c[key])
            print('stable',key,d[key])
