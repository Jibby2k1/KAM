"""Audit only the aggregate claims, without text or model outputs."""
from pathlib import Path
import json,math
def check():
 root=Path(__file__).parent
 r=json.loads((root/'summary.json').read_text())
 m=json.loads((root/'shared.json').read_text())
 assert r['total']==257073 and m['shared']==14020
 for k in 'WF':
  for q in ['dot','radial','count']:
   x=r['panels'][k+q]
   c=x['cost']
   for name,v in x.items():
    if name=='cost':continue
    a,b=name.split('-')
    assert math.isclose(c[a]-c[b],v['gain'],abs_tol=1e-11)
    assert math.isclose(sum(v['seeds'])/len(v['seeds']),v['gain'],abs_tol=1e-11)
   if q=='count':continue
   assert x['raw-joint']['interval'][0]>.001 and min(x['raw-joint']['seeds'])>0
   for pair in ['sham-union','explicit-union']:
    assert min(x[pair]['seeds'])>0
    assert (x[pair]['interval'][0]>.001)==(k=='W')
 for q in ['dot','radial']:
  v=m[q]
  for key in ['shared','exclusive']:
   assert abs(v[key]['gap'][0]-v[key]['W'][0]+v[key]['F'][0])<1e-11
  assert abs(v['shared']['gap'][0]+v['exclusive']['gap'][0]-v['total'][0])<1e-11
 print('Brown transfer score identities and decision thresholds verified.')
if __name__=='__main__':check()
