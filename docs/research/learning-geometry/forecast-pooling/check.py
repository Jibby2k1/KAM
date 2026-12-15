from pathlib import Path
import csv,statistics
root=Path(__file__).resolve().parent
def rows(p):
 with (root/p).open() as f:return list(csv.DictReader(f))
def key(r):return (r['panel'],r['model'],int(r['seed']))
q=rows('scores.csv')
s={(key(r),r['mode']):float(r['nll']) for r in q}
assert len(q)==len(s)==96
comp=rows('components.csv')
assert len(set(key(r) for r in comp))==len(comp)==24
for r in comp:
 x=key(r);a,b,c,total,pool=[float(r[k]) for k in ['individual','diversity','blend','total','pooled']]
 assert min(b,c)>=-1e-11
 assert abs(a+b+c-total)<1e-11 and abs(2*(a+b)-pool)<1e-11
 assert abs(s[x,'own']-s[x,'matched']-total)<1e-5
tests=rows('tests.csv')
assert len(tests)==4
for r in tests:
 v=[]
 for seed in range(71000,71003):
  k=('pnnl',r['model'],seed)
  v.append(s[k,r['reference']]-s[k,'matched'])
  assert abs(v[-1]-float(r['s'+str(seed-71000)]))<1e-11
 assert abs(statistics.mean(v)-float(r['mean']))<1e-11
 assert str(min(v+[float(r['low'])])>0)==r['pass']
 print(r['model'],r['reference'],r['pass'])
