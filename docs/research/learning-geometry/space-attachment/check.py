import json,math
from pathlib import Path
def read(n):return json.loads(Path(__file__).with_name(n+'.json').read_text())
e=read('effects')
s=e['SM']
assert read('coverage')['fit']['changed']==413491
assert set(s['net'])=={'fineweb','c4','arxiv','pubmed'}
for m in ['first','interaction']:
    assert all(v['ci'][0]>0 and min(v['seeds'])>0 for v in s[m].values())
assert sum(x>0 for v in s['net'].values() for x in v['seeds'])==10
h=read('entropy')
def eq(x,y):assert math.isclose(x,y,abs_tol=1e-8)
for n in s['net']:
    for k in 'SM':
        r=h[k][n]
        eq(r['total'],r['edited']+r['other'])
    assert h['M'][n]['total']>h['S'][n]['total']
    for i in range(3):
        def v(k,m):return e[k][m][n]['seeds'][i]
        for m in s:
            eq(v('SM',m),v('S512',m)-v('M512',m))
        for k in ('S512','M512','SM'):
            eq(v(k,'net'),v(k,'radialScore')-v(k,'dotScore'))
            eq(v(k,'interaction'),v(k,'first')+v(k,'second'))
def avg(k,m):return sum(r['mean'] for r in e[k][m].values())/4
assert .7435<avg('SM','interaction')/avg('S512','interaction')<.7445
print('Matched space attachment and count contrasts verified.')
