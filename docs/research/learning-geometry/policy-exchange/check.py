"""Check paired summary identities. No individual text needed."""
from pathlib import Path
import json,math
def read(name):return json.loads(Path(__file__).with_name(name+'.json').read_text())
r,b,o=map(read,['results','broader','offsets'])
assert set(r)==set(b)=={'c4','arxiv','pubmed'}
assert sum(v['tokens'] for v in r.values())==191077
assert sum(v['all']['tokens'] for v in b.values())==235692
def eq(a,c,tol=1e-8):assert abs(a-c)<tol,(a,c)
for n,panel in r.items():
 a=b[n];x,y=[a[g]['tokens'] for g in ['same','different']]
 assert x==panel['tokens'] and x+y==a['all']['tokens']
 for q in ['dot','radial']:
  z=panel[q]
  passed=z['balanced']['mean']>.6 and min(z['query']['ci'][0],z['specific']['ci'][0],*z['specific']['byAssignment'])>0
  assert passed==z['passes']==(q=='radial')
  eq(z['restored']['mean'],0,.00001)
  for i in range(9):
   eq(z['specific']['fits'][i],z['query']['fits'][i]-z['random']['fits'][i])
   for m in ['query','both','residual']:
    eq(z[m]['fits'][i],a['same'][q][m]['avg']['fits'][i],.002)
   for m in a['all'][q]:
    def val(g):return a[g][q][m]['avg']['fits'][i]
    eq(val('all'),(x*val('same')+y*val('different'))/(x+y))
   if q=='radial':
    assert z['specific']['fits'][i]>0 and a['all'][q]['query']['avg']['fits'][i]>0
 for k in 'SM':
  d=o[n+k]
  for i in range(9):
   eq(d['radialVsDot']['fits'][i],d['rawGap']['fits'][i]+d['radial']['query']['fits'][i]-d['dot']['query']['fits'][i])
print('Policy exchange, denominators and paired control comparisons checked.')
