"""Fixed descriptive mechanism decisions. No predictive promotion rule."""
import csv
import math
import sys

if not __debug__:
    raise RuntimeError('Enable assertions.')

STEPS = ('1','0.5','-1')
MAPS = ('aligned','conjugate','difference')
CUT = {'opposition':.5,'cancellation':.5,'fidelity':.75}
KEYS = {(m,t,k) for m in MAPS for t in ('slope',*STEPS) for k in CUT
        if t!='slope' or k!='fidelity'}


def decide(rows):
    results = {}
    for r in rows:
        m,t,k = key = r['map'],r['step'],r['metric']
        assert key in KEYS and key not in results
        missing = int(r['undefined_draws'])
        assert int(r['draws'])==50000 and 0<=missing<=50000
        if missing or r['estimate'] in ('',None):
            assert k!='opposition' and r['lo'] in ('',None) and r['hi'] in ('',None)
            results[key] = 'undefined'
            continue
        lo,x,hi = (float(r[v]) for v in ('lo','estimate','hi'))
        assert all(math.isfinite(z) for z in (lo,x,hi)) and lo<=hi
        threshold = 0 if m=='difference' else CUT[k]
        if m=='difference':
            results[key] = 'higher' if lo>0 else 'lower' if hi<0 else 'unresolved'
        else:
            results[key] = 'pass' if lo>threshold else 'shortfall' if hi<threshold else 'unresolved'
    assert set(results)==KEYS
    claims = {}
    for m in MAPS[:2]:
        def met(steps,metrics):
            return all(results[m,t,k]=='pass' for t in steps for k in metrics)
        slope = met(['slope'],['opposition','cancellation'])
        faithful = met(STEPS,['fidelity'])
        realized = met(STEPS,['opposition','cancellation'])
        claims[m] = dict(first_order=slope,linear_fidelity=faithful,realized=realized,
                         joint=slope and faithful and realized)
    claims['comparison'] = dict(
        stronger_aligned_cancellation=claims['aligned']['joint'] and all(
            results['difference',t,'cancellation']=='higher' for t in ('slope',*STEPS)),
        both_maps=claims['aligned']['joint'] and claims['conjugate']['joint'])
    return results,claims


def self_test():
    rows = []
    for m,t,k in sorted(KEYS):
        value = {'aligned':.99,'conjugate':.89,'difference':.10}[m]
        rows.append(dict(map=m,step=t,metric=k,estimate=value,lo=value-.01,
                         hi=value+.01,draws=50000,undefined_draws=0))
    assert all(decide(rows)[1]['comparison'].values())
    for r in rows:
        if r['map']=='difference' and r['step']=='0.5' and r['metric']=='cancellation':
            r['lo']=0.
        if r['map']=='conjugate' and r['step']=='slope' and r['metric']=='opposition':
            r['lo']=.5
    result,claims=decide(rows)
    assert not any(claims['comparison'].values())
    assert claims['conjugate']['linear_fidelity'] and not claims['conjugate']['first_order']
    for r in rows:
        if r['step']=='-1' and r['metric']=='fidelity' and r['map']!='conjugate':
            r.update(undefined_draws=1,lo='',hi='')
    result,claims=decide(rows)
    assert result['aligned','-1','fidelity']=='undefined' and not claims['aligned']['joint']
    print('Separate mechanism gates, control comparisons, strict boundaries and undefined draws passed.')


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use no arguments or --self-test')
    else:
        with open('tests.csv') as f:
            results,claims=decide(csv.DictReader(f))
        for key,value in results.items():
            print(*key,value)
        for label,summary in claims.items():
            print(label,summary)
        print('Exploratory mechanism diagnostic only. No predictive promotion.')
