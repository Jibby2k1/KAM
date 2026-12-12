"""Rebuild published summaries from the released CSVs. Python standard library."""
from collections import defaultdict
from pathlib import Path
from csv import DictReader
from math import isclose
def rows(name):
    with Path(name).open() as f:
        return list(DictReader(f))
def close(x,y):
    assert isclose(x,y,abs_tol=1e-9), (x,y)
def key(r):
    return r['decoder'],r['source'],r['table']
groups=defaultdict(list)
for r in rows('xpieceinterpolate-v1/samples.csv'):
    groups[key(r)].append(r)
assert len(groups)==8
shares=[]
for c in rows('xpieceinterpolate-v1/cells.csv'):
    group=groups.pop(key(c))
    assert [float(r['t']) for r in group]==[i/16 for i in range(17)]
    gap=float(group[-1]['P'])-float(group[0]['P'])
    close(gap,float(c['gap']))
    base=(float(c['D_loss'])+float(c['C_loss']))/2
    excess=max(float(r['loss'])-base for r in group[1:-1])
    close(excess,float(c['excess']))
    assert excess<=.05
    for k in 'AMR':
        w=[1]+[4 if i%2 else 2 for i in range(1,16)]+[1]
        integral=sum(v*float(r['d'+k]) for v,r in zip(w,group))/48
        close(integral,float(c[k]))
    close(float(c['M'])/gap,float(c['share']))
    shares.append(float(c['share']))
assert not groups
print('Joint share range', min(shares), max(shares))
r=rows('xpiecereader-v1/results.csv')
early=[v for v in r if v['step']=='128' and v['group']=='MLP']
late=[v for v in r if v['step']=='1024' and v['group']=='MLP']
assert len(early)==len(late)==4
assert all(v['decision']=='pass' and float(v['margin_lo'])>0 for v in early)
assert all(float(v['damage'])>.05 and v['decision']!='pass' for v in late)
print('Early shares',[float(v['credit'])/float(v['reader']) for v in early])
orders=defaultdict(list)
for v in rows('xpiecepaths-v1/orders.csv'):
    if v['step']=='1024':
        orders[v['order']].append(float(v['max_damage']))
assert len(orders)==6 and all(len(v)==8 for v in orders.values())
assert sorted(k for k,v in orders.items() if max(v)<=.05)==['MAR','MRA']
print('Worst swap excess',max(map(max,orders.values())))
