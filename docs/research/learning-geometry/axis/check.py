"""Reconcile published aggregates. Independent resampling requires group-level data."""
import csv
from math import isclose
from pathlib import Path
from statistics import mean
assert __debug__, 'Run without -O'
def rows(name):
    with Path(__file__).with_name('README.md').parent.joinpath(name+'.csv').open(newline='') as handle:
        return list(csv.DictReader(handle))
def near(a,b):
    assert isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-11),(a,b)
def check_decisions(name,n):
    data=rows(name)
    assert len(data)==n
    counts={}
    for r in data:
        scores=[float(r['s'+str(s)]) for s in range(7311,7317)]
        est=mean(scores)
        near(est,r.get('bpb',r.get('mean')))
        assert sum(v>0 for v in scores)==int(r['positive'])
        floor=.001
        plus,minus='positive','negative'
        if name=='neighbors':
            plus,minus='pass','harm'
            if r['measure'].endswith('bits'):floor=.0005
            if r['measure'].endswith('mse'):floor=0
        left=float(r.get('min_omit',r.get('minimum_omission')))
        right=float(r.get('max_omit',r.get('maximum_omission')))
        up=est>=floor and float(r['lower'])>0 and left>0 and sum(x>0 for x in scores)>=5
        down=est<=-floor and float(r['upper'])<0 and right<0 and sum(x<0 for x in scores)>=5
        decision=plus if up else minus if down else 'unresolved'
        assert decision==r['decision'],(name,r)
        counts[decision]=counts.get(decision,0)+1
    print(name,counts)
for name,n in [('contrasts',18),('component-contrasts',30),('neighbors',12)]:check_decisions(name,n)
sites=rows('component-sites')
panels=[r for r in sites if r['stage']=='D216']
assert len(panels)==5
assert [sum(int(r[k]) for r in panels) for k in ['windows','bytes','tokens','unseen']]==[3141,201024,67927,170]
rotation={(r['panel'],r['stage']):r for r in rows('sites')}
scores={}
for r in rows('component-scores'):
    assert int(r['windows'])*64==int(r['bytes']) and 0<=float(r['accuracy'])<=1
    near(2**(float(r['bpb'])*int(r['bytes'])/int(r['tokens'])),r['ppl'])
    scores.setdefault((r['panel'],r['stage']),{})[r['arm']]=float(r['bpb'])
for r in sites:
    key=r['panel'],r['stage']
    a,b=scores[key],rotation[key]
    for col in ['native','angular','AB']:
        near(a[col],b[dict(native='native',angular='remove',AB='restore')[col]])
    for col in ['A','B','last']:near(a[col]-a['native'],r[col])
    near(a['A']-a['last'],r['A_minus_last'])
    near(a['AB']-a['A']-a['B']+a['native'],r['interaction'])
    near(a['AB']-a['native'],r['total'])
    near(float(b['remove'])-float(b['sham']),b['excess'])
    near(float(b['restore'])-float(b['sham_restore']),b['remaining'])
for prefix,table in [('',list(rotation.values())),('component-',sites)]:
    for r in rows(prefix+'contrasts'):
        def estimate(stage):
            values=[float(z[r['contrast']]) for z in table if z['stage']==stage
                    and (z['panel']=='Web')==(r['sample']=='Web')]
            assert len(values)==(1 if r['sample']=='Web' else 4)
            return mean(values)
        stages=r['stage'].split('-')
        near(estimate(stages[0])-(estimate(stages[1]) if len(stages)>1 else 0),r['bpb'])
coverage=rows('vote/coverage')
assert [sum(int(r[k]) for r in coverage) for k in ('matched','total')]==[4078,25128]
for r in rows('blend/accounting'):
    near(float(r['linear'])-float(r['penalty']),r['vs_equal_mean'])
    near(float(r['vs_equal_mean'])+float(r['jensen']),r['vs_permutation'])
    assert float(r['jensen'])>=0 and float(r['penalty'])>=0
for r in rows('vote/accounting'):
    near(float(r['Brier_method'])-float(r['Brier_uniform']),r['Brier_net'])
    near(float(r['lost_uncertainty'])-float(r['agreement_gain']),r['Brier_net'])
print('Scores, coverage, controls and decomposition agree.')
prior=rows('prior-scores')
assert len(prior)==144
idx={(r['panel'],r['step'],r['kind'],r['arm']):r for r in prior}
assert len(idx)==len(prior)
for r in prior:
    near(mean(float(r['s'+str(s)]) for s in range(7311,7317)),r['bpb'])
    near(2**float(r['bits_per_token']),r['ppl'])
    if r['panel']=='Technical':
        for field in ['bpb','accuracy','bits_per_token']:
            near(r[field],mean(float(idx[site,r['step'],r['kind'],r['arm']][field]) for site in ['Godot','OpenTelemetry','Electron','CCOS']))
    else:
        near(float(r['bpb'])*int(r['bytes'])/int(r['tokens']),r['bits_per_token'])
comparisons={}
for r in rows('prior-contrasts'):
    key=(r['family'],r['step'],r['contrast'])
    if r['variant']=='fresh':
        def v(k,a):return float(idx[key[0],key[1],k,a]['bpb'])
        d,p=[v(k,'raw')-v(k,'prior') for k in 'DP']
        estimates={'raw_D-prior_D':d,'raw_P-prior_P':p,'prior_D-prior_P':v('D','prior')-v('P','prior'),'effect_P-effect_D':p-d}
        for k in 'DP':estimates['shuffle_'+k+'-prior_'+k]=v(k,'shuffle')-v(k,'prior')
        near(estimates[key[2]],r['bpb'])
    effects=[float(r['s'+str(s)]) for s in range(7311,7317)]
    b=mean(effects)
    near(b,r['bpb'])
    up=b>=.002 and float(r['lower'])>0 and float(r['min_omit'])>0 and sum(x>0 for x in effects)>=5
    down=b<=-.002 and float(r['upper'])<0 and float(r['max_omit'])<0 and sum(x<0 for x in effects)>=5
    status='positive' if up else 'negative' if down else 'unresolved'
    assert status==r['decision']
    assert r['variant'] not in comparisons.setdefault(key,{})
    comparisons[key][r['variant']]=status
assert len(comparisons)==24
assert all(set(t)=={'fresh','archived','overlap'} and len(set(t.values()))==1 for t in comparisons.values())
assert sum(t['fresh']=='positive' for t in comparisons.values())==16
print('Prior comparison and both archived substitutions agree. 16 positive, 8 unresolved.')
