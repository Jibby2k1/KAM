import csv, math, pathlib,statistics
base=pathlib.Path(__file__).resolve().parent
def read(name):
 with (base/name).open() as f:return list(csv.DictReader(f))
scores=read('scores.csv')
tests=read('tests.csv')
assert len(scores)==96 and len(tests)==32
panels=['abstract','kube','wire','bill']
def subset(rows,p,a):return [r for r in rows if (r['panel'],r['arch'])==(p,a)]
def values(p,a,metric):
 rows=subset(scores,p,a)
 return [[float(next(r[metric] for r in rows if r['arm']==k and int(r['seed'])==s)) for k in 'SGAR'] for s in range(71000,71003)]
if __name__=='__main__':
 for p in panels:
  for a in 'DI':
   x=values(p,a,'nll')
   for losses,perps in zip(x,values(p,a,'ppl')):
    for l,q in zip(losses,perps):assert math.isclose(math.exp(l),q,rel_tol=1e-12)
   diff=[u-g for s,g,u,r in x]
   ds=[(s-g+u-r)/2 for s,g,u,r in x]
   ls=[(s-u+g-r)/2 for s,g,u,r in x]
   inter=[s+r-g-u for s,g,u,r in x]
   assert max(inter)<0
   t={row['measure']:row for row in subset(tests,p,a)}
   for k,v in zip(['direction','length','difference','interaction'],[ds,ls,diff,inter]):
    for y,col in zip([statistics.mean(v)]+v,['mean','seed1','seed2','seed3']):
     assert abs(float(t[k][col])-y)<1e-10
   decision='unresolved'
   if float(t['direction']['low'])>0 and float(t['difference']['low'])>0 and min(diff)>0:decision='direction'
   if float(t['length']['low'])>0 and float(t['difference']['high'])<0 and max(diff)<0:decision='length'
   assert all(r['decision']==decision for r in t.values())
   print(p,a,decision)
 assert sum(float(r['high'])<0 for r in tests if r['measure']=='interaction')==7
