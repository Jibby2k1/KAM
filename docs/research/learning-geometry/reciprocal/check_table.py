"""Check the interaction arithmetic and direction rules from public means."""
import csv
import math
from pathlib import Path

def read(name):
    with Path(__file__).with_name(name+'.csv').open() as f:
        return list(csv.DictReader(f))

means, gates = read('means'), read('gates')
assert len(means)==104 and len(gates)==96
loss = {}
for r in means:
    v = float(r['NLL'])
    assert math.isclose(math.exp(v),float(r['PPL']))
    loss[r['panel'],r['axis'],r['arm']] = v*1000
assert len(loss)==104
by_cell = {}
for r in gates:
    p,a = r['panel'],r['axis']
    t,test = r['test'].split('-')
    original = loss[p,a,'Gwith'+t]-loss[p,a,'G']
    edited = loss[p,a,t+'t']-loss[p,a,t]
    target = dict(original=original,edited=edited,interaction=original+edited)
    assert abs(float(r['mnat'])-target[test])<1e-8
    qualified = float(r['low'])>0 and int(r['positive'])>=13
    assert qualified==(int(r['sign'])==1)
    by_cell.setdefault((p,a,t),{})[test]=qualified
assert len(by_cell)==32 and all(len(v)==3 for v in by_cell.values())
for test in ['original','edited','interaction']:
    print(test, sum(v[test] for v in by_cell.values()))
for p in ['wire','bill','abstract','kube']:
    print(p, [a+t for (q,a,t),v in by_cell.items() if p==q and all(v.values())])
for pair in [('wire','bill'),('abstract','kube')]:
    print(pair, [t for t in ['S1','R1','S2','R2'] if all(all(by_cell[p,a,t].values()) for p in pair for a in 'OP')])
