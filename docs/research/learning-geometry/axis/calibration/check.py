"""Verify public aggregate arithmetic, decision rules and outward-rounded loss bounds."""
import csv
from pathlib import Path
from fractions import Fraction as F
from math import isclose
from statistics import mean
root=Path(__file__).resolve().parent
assert __debug__, 'Run without -O'
def rows(name):
    with (root/(name+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))
def close(a,b,tol=1e-10):
    assert isclose(float(a),float(b),abs_tol=tol,rel_tol=1e-11),(a,b)
def seeds(r):
    return [float(r['s'+str(s)]) for s in range(7311,7317)]
def classify(r):
    v=seeds(r)
    z=mean(v)
    close(z,r.get('benefit',r.get('bpb')))
    up=z>=.002 and float(r.get('lo',r.get('lower')))>0 and float(r.get('min_delete'))>0 and sum(s>0 for s in v)>=5
    down=z<=-.002 and float(r.get('hi',r.get('upper')))<0 and float(r.get('max_delete'))<0 and sum(s<0 for s in v)>=5
    decision='positive' if up else 'negative' if down else 'unresolved'
    assert r['decision']==decision
    return decision
a=rows('../assignment/contrasts')
assert len(a)==8 and all(classify(r)=='unresolved' for r in a)
c=rows('../assignment/coverage')
assert sum(int(r['pairs']) for r in c if r['rule']=='token')==5188
assert sum(int(r['pairs']) for r in c if r['rule']=='position')==484
print('Matched assignment decisions and denominators agree.')
selection=rows('choices')
assert len(selection)==24 and all(r['global_method']=='full' and float(r['global_rho'])==.5 and float(r['scale'])==.5 for r in selection)
score={(r['panel'],r['kind'],r['arm'],r['method']):r for r in rows('scores')}
assert len(score)==120
for key,r in score.items():
    close(mean(seeds(r)),r['bpb'])
    close(2**float(r['bits_per_token']),r['ppl'])
    if key[0]=='Technical':
        for field in ['bpb','bits_per_token','accuracy']:
            close(r[field],mean(float(score[(s,)+key[1:]][field]) for s in ('Godot','OpenTelemetry','Electron','CCOS')))
    else:
        close(float(r['bpb'])*int(r['bytes']),float(r['bits_per_token'])*int(r['tokens']))
    if key[-1]=='global':close(r['bpb'],score[key[:3]+('full',)]['bpb'])
effects=rows('contrasts')
assert len(effects)==22 and sum(classify(r)=='positive' for r in effects)==16
for r in effects:
    def b(k,u,m):return float(score[r['family'],k,u,m]['bpb'])
    q={'calibrated_prior_D_minus_P':b('D','prior','global')-b('P','prior','global')}
    for k in 'DP':
        raw=b(k,'raw','native');prior=b(k,'prior','native')
        x=b(k,'raw','global');y=b(k,'prior','global')
        q.update({k+'_raw_refit':raw-x,k+'_prior_refit':prior-y,k+'_remaining':x-y,
                  k+'_raw_refit_vs_prior_native':x-prior,k+'_reduction':raw-prior-(x-y)})
    close(r['bpb'],q[r['contrast']])
for panel in ['Web','Godot','OpenTelemetry','Electron','CCOS']:
    for k in 'DP':
        for u in ('raw','prior'):
            b=[r for r in rows('strata') if (r['panel'],r['kind'],r['arm'])==(panel,k,u)]
            assert len(b)==3 and sum(int(r['n']) for r in b)==int(score[panel,k,u,'global']['tokens'])
            for field,method in [('native','native'),('calibrated','global')]:
                close(sum(float(r[field]) for r in b),score[panel,k,u,method]['bpb'])
print('All 120 score rows, frequency bands and 22 calibration decisions agree.')
def index(name):
    return {(r['panel'],r['kind'],int(r['seed'])):r for r in rows(name)}
raw=index('integers');published=index('bounds')
assert raw.keys()==published.keys() and len(raw)==84
def endpoint(units,den,up):
    # ln 2 times 2^32 is between the two integer values.
    return F(units,den*(2977044467 if (units>=0)==up else 2977044480))
cert={}
for cell,r in raw.items():
    v=published[cell];n=int(r['bytes'])
    assert n==int(v['bytes']) and int(r['tokens'])==int(v['tokens'])
    for tag in ['raw','prior','oracle','gap']:
        if tag=='gap':
            x=int(r['oracle_lower'])-int(r['prior_upper'])
            y=int(r['oracle_upper'])-int(r['prior_lower'])
        else:
            x,y=int(r[tag+'_lower']),int(r[tag+'_upper'])
        low,high=endpoint(x,n,False),endpoint(y,n,True)
        assert 0<=low-F(v[tag+'_low'])<F(1,10**9)
        assert 0<=F(v[tag+'_high'])-high<F(1,10**9)
        assert low<=F(v[tag])<=high and high-low<F(85,10**6)
    cert[cell]=(low,high)
    assert (low>0 and v['sign']=='prior') or (high<0 and v['sign']=='hindsight')
    assert (low>F(1,500) or high<F(-1,500))==(v['material']=='yes')
sites=['Godot','OpenTelemetry','Electron','CCOS']
for k in 'DP':
    for s in range(7311,7317):
        for label,ps in [('SeparateTechnicalEqual',sites),('SeparateTechnicalBytes',sites),('SeparateAllBytes',['Web']+sites)]:
            w=[1 if label.endswith('Equal') else int(raw[p,k,s]['bytes']) for p in ps]
            cert[label,k,s]=tuple(sum(a*cert[p,k,s][j] for p,a in zip(ps,w))/sum(w) for j in [0,1])
        assert cert['AllShared',k,s][0]>F(4729,100000)>0>cert['SeparateAllBytes',k,s][1]
        assert cert['Web',k,s][0]>F(5886,100000)
assert len(rows('summary'))==20
for r in rows('summary'):
    parts=[cert[r['panel'],r['kind'],s] for s in range(7311,7317)]
    assert 0<=mean(l for l,h in parts)-F(r['lower'])<F(1,10**9)
    assert 0<=F(r['upper'])-mean(h for l,h in parts)<F(1,10**9)
    assert int(r['prior'])==sum(l>0 for l,h in parts)
    assert int(r['hindsight'])==sum(h<0 for l,h in parts)
    assert int(r['material_prior'])==sum(l>F(1,500) for l,h in parts)
    assert int(r['material_hindsight'])==sum(h<F(-1,500) for l,h in parts)
print('All 84 numerical enclosures and all 20 summaries agree with the integer endpoint receipts.')
