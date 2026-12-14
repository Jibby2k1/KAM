"""Recompute development point estimates and decisions from the aggregate tables."""
from pathlib import Path
import math,csv
if not __debug__:
    raise RuntimeError('Assertions must be enabled')
root=Path(__file__).parent
def read(k,s):
    return list(csv.DictReader((root/f'{k}-{s}.csv').open()))
for k,n in [('partition',56),('scalar',72)]:
    scores=read(k,'scores')
    table={(r['model'],r['training'],r['arm']):r for r in scores}
    for r in scores:
        assert abs(float(r['nll'])-float(r['binary'])-float(r['cond']))<1e-10
        assert abs(float(r['ppl'])-math.exp(float(r['nll'])))<1e-9
    tests=read(k,'tests')
    assert len(tests)==len(set((t['model'],t['contrast']) for t in tests))==n
    for t in tests:
        h,a,vs,b,m=t['contrast'].split('_')
        assert vs=='vs'
        def loss(x):return float(table[t['model'],h,x][m])
        assert abs(loss(b)-loss(a)-float(t['mean']))<1e-10
        plus=float(t['low'])>0 and int(t['positive'])>=13 and float(t['min_delete'])>0
        minus=float(t['high'])<0 and int(t['positive'])<=3 and float(t['max_delete'])<0
        assert int(t['decision'])==int(plus)-int(minus)
    for r in read(k,'gate'):
        if r['contrast'].startswith('specificity_'):continue
        sel=[t for t in tests if t['contrast'][2:]==r['contrast']]
        assert len(sel)==4
        for key,sign in [('pass',1),('reverse',-1)]:
            assert int(r[key])==all(int(t['decision'])==sign for t in sel)
        if k=='scalar':
            assert int(r['equivalent_1mn'])==all(float(t['low'])>-.001 and float(t['high'])<.001 for t in sel)
    print(k,n,'point estimates and decision flags checked')
genre = {}
for r in read('masktransfer', 'scores'):
    if r['policy'] == 'refitted':
        genre[r['source'],r['model'],r['objective'],r['arm']] = r
tests = read('masktransfer', 'tests')
assert len(tests) == 156 and len(genre) == 48
for t in tests:
    def genre_loss(arm):
        r = genre[t['source'], t['model'], t['objective'], arm]
        metric = t['metric']
        if metric == 'no_immediate':
            return float(r['new']) + float(r['nonadjacent'])
        return float(r[metric])
    estimate = genre_loss(t['reference']) - genre_loss(t['candidate'])
    assert abs(estimate - float(t['mean'])) < 1e-10
    if int(t['decision']):
        assert (float(t["low"])>0 and float(t["min_delete"])>0 and int(t["positive"])>=13) if int(t["decision"])==1 else (float(t["high"])<0 and float(t["max_delete"])<0 and int(t["positive"])<=3)
        assert float(t['equal_cluster']) * int(t['decision']) > 0
    else:
        assert not (float(t['low']) > 0 and float(t['min_delete']) > 0
                    and int(t['positive']) >= 13 and float(t['equal_cluster']) > 0)
        assert not (float(t['high']) < 0 and float(t['max_delete']) < 0
                    and int(t['positive']) <= 3 and float(t['equal_cluster']) < 0)
print("masktransfer", len(tests), "estimates and flags checked")
