"""Check the reported decisions with Python 3. No private models or inputs needed."""
import csv
from pathlib import Path
from math import log,exp
from statistics import mean
from collections import defaultdict
assert __debug__
root=Path(__file__).resolve().parent
def rows(name):
    with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def eq(x,y):
    assert abs(float(x)-float(y))<1e-10,(x,y)
def starts(row):
    return [float(row['s'+str(j)]) for j in range(7311,7317)]
def h(t):return -t*log(t)-(1-t)*log(1-t)
laws=rows('state/evidence')
assert len(laws)==5
for r in laws:
    c=h(.5+.3*float(r['rho']))-h(.8)
    eq(c,r['conditional_information'])
    eq(c+float(r['affine_excess_reduced']),r['affine_cue_gain'])
    eq(log(2)-h(.8),r['affine_cue_gain'])
    assert abs(c-float(r['mlp_cue_gain']))<2e-6
print('Five laws give the same affine cue gain.')
for source,n in [('pair',72),('controls',120)]:
    def key(r):return (r.get('version'),r['regime'],r['shift'])
    table={(key(r),r['arm']):r for r in rows(source+'/summary')}
    tests=rows(source+'/contrast')
    assert len(tests)==n
    by=defaultdict(list)
    for r in tests:
        a=table[key(r),r['arm']]
        c,m=r['control'],r['measure']
        if c=='uniform':ref=log(2)
        elif c=='eraseA':ref=float(a['noA_key'])
        elif c=='wrong':ref=float(a['wrong'])
        else:ref=float(table[key(r),c][m])
        d=(ref-float(a[m]))*(1 if m=='nll' else -1)
        eq(d,r['saving'])
        eq(mean(starts(r)),d)
        count=sum(v>0 for v in starts(r))
        eq(r['positive'],count)
        ok=d>=(.01 if m=='nll' else .05) and float(r['lower'])>0 and count>=5
        assert str(ok)==r['passed']
        by[key(r),r['arm']].append(ok)
    decisions=rows(source+'/decisions')
    assert len(decisions)==len(by)==8
    for r in decisions:
        events=by[key(r),r['arm']]
        eq(sum(events),r['passed'])
        eq(len(events),r['total'])
        assert str(all(events))==r['success']
        assert all(events)==(source=='pair' and r['arm']=='SO')
        eq(table[key(r),'SO']['key'],1)
        if source=='controls':eq(table[key(r),'RO']['key'],1)
    print(source,n,'comparisons checked. Successful settings',sum(all(x) for x in by.values()))
support=rows('pair/support')
for arm,total in [('SO',256),('DO',128),('PO',128),('XO',256)]:
    assert [int(x['correct']) for x in support if x['arm']==arm]==[total]*12
b=defaultdict(list)
for r in rows('dynamics/blocks'):
    b[int(r['step']),r['arm']].append(float(r['key']))
for r in rows('dynamics/curve'):
    v=b[int(r['step']),r['arm']]
    assert len(v)==24
    eq(mean(v),r['key'])
C=rows('dynamics/contrasts')
assert len(C)==18
for r in C:
    step=int(r['step'])
    v=[]
    for S,M,H,R in zip(*(b[step,k] for k in 'SMHR')):
        L=((S-H)+(M-R))/2
        Z=((S-M)+(H-R))/2
        v.append({'S-H':S-H,'M-R':M-R,'H-R':H-R,'S-M':S-M,'L':L,'Z':Z,
                  'S-R':S-R,'L-Z':L-Z,'interaction':(S-H)-(M-R)}[r['contrast']])
        eq(L+Z,S-R)
    eq(mean(v),r['estimate'])
    eq(sum(z>0 for z in v),r['positive_blocks'])
    eq(sum(z<0 for z in v),r['negative_blocks'])
    lo,hi=map(float,(r['lower'],r['upper']))
    assert str(mean(v)>=.05 and lo>0 and sum(z>0 for z in v)>=18)==r['positive_pass']
    assert str(lo>-.05 and hi<.05)==r['within_margin']
print('Factorial identity and all 18 block comparisons checked.')
scores=rows('text/scores')
seeds=rows('text/seeds')
for s in scores:
    subset=[r for r in seeds if r['arm']==s['arm'] and r['step']==s['step'] and
            (r['site']==s['site'] or (s['site']=='Technical' and r['site']!='Web'))]
    assert len(subset)==(24 if s['site']=='Technical' else 6)
    for name in ('bpb','nll','accuracy'):eq(s[name],mean(float(q[name]) for q in subset))
    eq(s['ppl'],exp(float(s['nll'])))
for seed in range(7311,7317):
    for arm in ['S','L','H','D','first','second','off','roll']:
        part=[r for r in seeds if r['seed']==str(seed) and r['step']=='216' and r['arm']==arm]
        assert len(part)==5 and sum(int(r['tokens']) for r in part)==67927 and sum(int(r['bytes']) for r in part)==201024
contrasts=rows('text/contrast')
assert len(contrasts)==10
for r in contrasts:
    v=starts(r)
    loss={s['arm']:float(s['bpb']) for s in scores if s['site']==r['family'] and s['step']=='216'}
    d=loss[r['control']]-loss['S']
    eq(mean(v),d)
    eq(d,r['saved'])
    eq(sum(z>0 for z in v),r['positive'])
    assert abs(d)<.001 and r['decision']=='unresolved'
entropy=rows('text/entropy')
for r in entropy:eq(float(r['decrease'])-float(r['kl']),r['base_logit_gain'])
assert sum(int(r['positive_cells']) for r in entropy)==178
print('Checked text scores, denominators, entropy accounting and all ten practical thresholds.')
