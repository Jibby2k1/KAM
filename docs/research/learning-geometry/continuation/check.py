import csv, math, statistics
from pathlib import Path
root=Path(__file__).resolve().parent
def rows(path):
 with (root/path).open() as f:return list(csv.DictReader(f))
scores=rows('repair/scores.csv')
assert len(scores)==48
for folder,expected in [('',4),('residual/',0)]:
 q=rows(folder+'comparisons.csv')
 b=rows(folder+'metrics.csv')
 primary=[r for r in q if r['pass']!='descriptive']
 assert len(primary)==12
 assert sum(r['pass']=='True' for r in primary)==expected
 for r in q:
  v={x['method']:float(x['nll']) for x in b if x['panel']==r['panel'] and x['class']=='2'}
  assert abs(v[r['reference']]-v[r['arch']]-float(r['mean']))<1e-10
  if r['pass']!='descriptive':
   assert str(min(float(r[key]) for key in ('low','seed1','seed2','seed3'))>0)==r['pass']
for r in rows('repair/tests.csv'):
 d=[]
 for seed in range(71000,71003):
  t={v['method']:v for v in scores if (v['model'],v['panel'],int(v['seed']))==(r['model'],r['panel'],seed)}
  assert len(t)==4
  for k,v in t.items():
   assert abs(math.exp(float(v['nll']))-float(v['ppl']))<1e-10
   saving=float(t['native']['nll'])-float(v['nll'])
   assert abs(saving-sum(float(v[z]) for z in ['space','digits','punctuation']))<1e-11
   if k=='lexical':d.append(saving)
 assert max(abs(x-float(r[y])) for x,y in zip(d,['s0','s1','s2']))<1e-11
 assert abs(statistics.mean(d)-float(r['mean']))<1e-11
 assert str(min(d+[float(r['low'])])>0)==r['pass']
 print(r['panel'],r['model'],statistics.mean(d),r['pass'])
