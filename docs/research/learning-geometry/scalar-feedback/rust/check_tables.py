"""Audit D versus all five controls using the released tables."""
from pathlib import Path
import csv
if not __debug__:raise RuntimeError('Assertions required')
def rows(name):
 with (Path(__file__).parent/(name+'.csv')).open() as f:return list(csv.DictReader(f))
scores=rows('scores')
index={(r['model'],r['objective'],r['head'],r['backbone']):r for r in scores}
assert len(index)==len(scores)==48
for r in scores:
 assert abs(float(r['nll'])-float(r['binary'])-float(r['conditional']))<1e-10
 assert int(r['works'])*150==int(r['targets'])
tests=rows('tests')
assert len(tests)==40
assert {(r['model'],r['objective'],r['head'],r['reference']) for r in tests}=={(m,h,f,b) for m in ['dot','radial'] for h in 'HS' for f in ['DR','I'] for b in 'BPCRM'}
for r in tests:
 assert r['candidate']=='D' and r['metric']=='nll'
 loss=lambda b:float(index[r['model'],r['objective'],r['head'],b]['nll'])
 assert abs(loss(r['reference'])-loss('D')-float(r['mean']))<1e-12
 pos=int(r['positive'])
 win=pos>=13 and min(float(r[k]) for k in ['low','min_delete','equal_cluster'])>0
 harm=pos<=3 and max(float(r[k]) for k in ['high','max_delete','equal_cluster'])<0
 assert int(r['decision'])==int(win)-int(harm)
flags={}
for f in ['DR','I']:
 def tests_for(b):return [r for r in tests if r['head']==f and r['reference']==b]
 def wins(b):return all(int(r['decision'])==1 for r in tests_for(b))
 def ni(b):return all(float(r['low'])>-.001 for r in tests_for(b))
 recovery=wins('B') and ni('C') and all(float(r['high'])<.001 for r in tests_for('C'))
 flags[f]=[recovery,recovery and wins('P'),recovery and ni('M') and ni('R')]
flags['both']=[all(pair) for pair in zip(flags['DR'],flags['I'])]
assert {r['head']:[int(r[k]) for k in ('recovery','position','replacement')] for r in rows('gate')}==flags
print('40 point estimates and decisions checked against aggregate tables')
