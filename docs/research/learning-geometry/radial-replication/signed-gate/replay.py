from pathlib import Path
import numpy as np,hashlib,json,ast
steps=(0,32,128,512,1024,1536,2048)
keys=['init','head','trace','rows']+[f'dev{j}' for j in steps]
def names(i):
 s,o=49201+i%6,i//6
 return [f'{a}-{seed}-{o}-L.npz' for a,seed in [('ldot',s),('lradial',s),('gdot',s),('gradial',s),('sdot',s),('sradial',s),('prefix',s)]]
def digest(a):
 return hashlib.sha256(a.tobytes()).hexdigest()
def read(p):
 assert hashlib.sha256(p.read_bytes()).hexdigest()==Path(str(p)+'.sha256').read_text().split()[0]
 return np.load(p)
def gate():
 r=Path('receipts')
 assert (r/'RUN.sha256').read_bytes()==Path('RUN.sha256').read_bytes()
 jobs=(r/'base.jobs').read_text().splitlines()
 assert jobs==Path('submitted.log').read_text().splitlines()[2:]
 acct={x[0]:x[1:] for x in [s.split('|') for s in (r/'base.accounting').read_text().splitlines()]}
 assert 0<len(jobs)==len(acct)<=8
 ids=[];seconds=0
 for line in jobs:
  job,a,ix=line.split(' ',2)
  state,exitcode,account,t,resources=acct.pop(job)
  assert state=='COMPLETED' and exitcode=='0:0' and a==account and a in ['uf-dsi','joel.harley']
  assert 'gres/gpu:l4=1' in resources and 'gres/gpu=1' in resources
  seconds+=int(t)
  runs=ast.literal_eval(ix)
  ids.extend(runs)
  assert (r/f'slurm-{job}.out').read_text().splitlines()==[n+' complete' for i in runs for n in names(i)]
 assert sorted(ids)==list(range(24)) and len(list(r.glob('*.npz')))==168
 old=Path('../xpieceprefix-v1/receipts')
 for i in range(24):
  *models,c=names(i)
  for f in models[:2]:
   with read(old/f) as src,read(r/f) as now:
    assert set(src.files)==set(now.files)
    for k in src.files:
     x,y=src[k],now[k]
     assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(i,f,k)
  for j,f in enumerate(models[2:]):
   with read(r/f) as z,read(r/models[j%2]) as ref:
    assert z['shared']==ref['init']
    for k in ('epochs','head','dev0','score0'):
     np.testing.assert_array_equal(z[k],ref[k])
    assert z['scales'].shape==(7,6) and (z['scales'][0]==0).all()
    assert z['grads'].shape==(2048,6) and np.isfinite(z['grads']).all()
  with read(r/c) as z:
   assert (z['peak'][2:]==0).all() and np.isfinite(z['peak']).all()
   assert z['scores'].shape==(4,3,1557,8,3)
   for a in range(2,4):
    for b in range(1,3):np.testing.assert_array_equal(z['scores'][a,0],z['scores'][a,b])
 print('48 local models reproduced all arrays, 96 matched initial states and scores, 24 prefix checks.',len(jobs),'jobs',seconds,'L4 seconds')
def load():
 gate()
 rows=[]
 for i in range(24):
  files=names(i)[:-1]
  paths=[Path('../xpieceprefix-v1/receipts')/f[1:] for f in files[:2]]+[Path('receipts')/f for f in files]
  for p in paths:
   with read(p) as z:rows.append(z['score2048'][:,:5])
 return np.stack(rows).reshape(4,6,8,1557,5).swapaxes(0,1)
if __name__=='__main__':gate()
