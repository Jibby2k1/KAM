"""Check numerical identities in the public aggregate release."""
import json,math
from pathlib import Path
root=Path(__file__).parent
def read(f):return json.loads((root/f).read_text())
def eq(a,b):assert math.isclose(a,b,abs_tol=1e-10),(a,b)
def check():
 b=read('segmentation.json');p=read('summary.json');e=read('effects.json')
 for k in 'WSF':
  panels=[b[n][k] for n in ['fineweb','c4','arxiv','pubmed']]
  assert sum(v['counts'][-1] for v in panels)==1637450
  for i in range(2):
   eq(sum(v['savings'][i]*sign for v,sign in zip(panels,[.5,.5,-.5,-.5])),b['gap']['WSF'.index(k)][i])
  r=p[k]
  for arm in ['radial','silu']:
   for metric,field in [('nativeGain','bpb'),('repeatGain','repeat')]:
    v=r[arm][metric]
    eq(r['dot'][field]-r[arm][field],v['mean'])
    eq(sum(v['seeds'])/3,v['mean'])
    eq(sum(v['panels'])/4,v['mean'])
  for arm in r:
   eq(r[arm]['repeat']-r[arm]['mix'],r[arm]['overRaw']['mean'])
  if k in e:
   for field in ['repeat','native']:
    row=e[k][field]['means']
    eq(row[0],row[1]+row[2])
    eq(row[0],r['radial'][field+'Gain']['mean'])
 print('Aggregate byte, score and intervention identities passed.')
if __name__=='__main__':check()
