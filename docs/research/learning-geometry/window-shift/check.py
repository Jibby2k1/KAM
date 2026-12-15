import csv
import math
from pathlib import Path

def read(name):
    with Path(__file__).with_name(name+'.csv').open() as f:
        return list(csv.DictReader(f))

def eq(a,b):
    assert abs(float(a)-float(b)) < 1e-8

tables = [read(k) for k in ('summary','splits','zero')]
assert all(len(a)==4 for a in tables)
for s,t,z in zip(*tables):
    p=s['panel']
    assert p==t['panel']==z['panel']
    eq(s['fraction'],int(s['helped'])/int(s['n']))
    eq(t['mean'],float(t['oracle'])-float(t['regret']))
    eq(t['pairs'],math.comb(16,8)//2)
    eq(z['excess'],float(s['mean'])-float(z['off']))
    d={r['arm']:r for r in read('dot') if r['panel']==p}
    u={r['control']:r for r in read('ordinary') if r['panel']==p}
    for r in d.values():
        eq(r['ppl'],math.exp(float(r['nll'])))
        eq(r['excess'],1000*(float(r['nll'])-float(r['dot_nll'])))
    for k,r in u.items():
        eq(r['U0_ppl'],math.exp(float(r['U0_nll'])))
        ref=d['G']['dot_nll'] if k=='Z' else d[k]['nll']
        eq(r['mean'],1000*(float(r['U0_nll'])-float(ref)))
    eq(float(d['switch']['excess'])-float(d['G']['excess']),s['mean'])
    print(p,'checked')
