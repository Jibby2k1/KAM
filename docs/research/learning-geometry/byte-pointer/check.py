"""Aggregate checks for the learned byte pointer."""
from pathlib import Path
import json, math
root=Path(__file__).parent
def load(n):return json.loads((root/n).read_text())
def eq(a,b):assert math.isclose(a,b,rel_tol=0,abs_tol=1e-10)
def check():
 s=load('summary.json');t=load('trace.json');o=load('oracle.json')
 assert set(s)=={'Wdot','Wradial','Fdot','Fradial'}
 for key,row in s.items():
  assert len(row)==5
  r=row['joss'];c=r['cost']
  assert r['bytes']==355018 and r['active']==(31992 if key[0]=='W' else 22602)
  for ctrl,entry in r['gain'].items():
   eq(entry['mean'],c[ctrl]-c['learn'])
   eq(sum(entry['seeds'])/3,entry['mean'])
   if ctrl in ['raw','fixed','sham']:
    assert entry['interval'][0]>.001 and min(entry['seeds'])>0
  assert 0<r['shamgate']<.01<r['gate']<1
  assert all(panel['cost']['learn']<panel['cost']['fixed'] for panel in row.values())
  for seed in o[key]:
   for weight,regret,gap in seed.values():
    assert 0<=weight<=1 and gap<1e-6 and math.isfinite(regret) and regret>0
  for arm in ['learn','fixed','sham']:
   assert len(t[key+arm])==3 and all(len(seed)==16 for seed in t[key+arm])
 print('Byte pointer aggregate checks passed.')
if __name__=='__main__':check()
