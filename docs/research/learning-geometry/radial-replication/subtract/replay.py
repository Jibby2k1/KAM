from pathlib import Path
import numpy as np,hashlib,json,ast
steps=(0,32,128,512,1024,1536,2048)
keys=['init','head','trace','rows']+[f'dev{j}' for j in steps]
def names(i):
 s,o=49811+i%6,i//6
 return [f'{a}-{s}-{o}-L.npz' for a in ('ldot','lradial','sdot','sradial','cdot','cradial','bdot','bradial')]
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
 assert sorted(ids)==list(range(24)) and len(list(r.glob('*.npz')))==192
 n=len(np.load('fresh.npy'))
 for i in range(24):
  paths=names(i)
  for j,f in enumerate(paths):
   with read(r/f) as z,read(r/paths[j%2]) as ref:
    if j>=2:
     assert z['shared']==ref['init']
     for k in ('epochs','head','dev0','score0'):
      np.testing.assert_array_equal(z[k],ref[k])
     assert z['scales'].shape==(7,6) and (z['scales'][0]==0).all()
     assert z['grads'].shape==(2048,6) and np.isfinite(z['grads']).all()
     for step in steps:
      a=z[f'geometry{step}']
      assert a.shape==(2,3,5) and np.isfinite(a).all()
      if not step:assert (a[:,:,:3]==0).all()
    assert z['score2048'].shape==(n,16)
    if j in (2,3):assert z['patches'].shape==(2,2,n)
 print('Verified 192 fits, 144 common starts with matched scores and development calibration.',len(jobs),'jobs',seconds,'L4 seconds')
def load():
 gate()
 rows=[];patch=[]
 for i in range(24):
  for j,f in enumerate(names(i)):
   with read(Path('receipts')/f) as z:
    rows.append(z['score2048'][:,:5])
    if j in (2,3):patch.append(z['patches'])
 return np.stack(rows).reshape(4,6,8,-1,5).swapaxes(0,1),np.stack(patch).reshape(4,6,2,2,2,-1).swapaxes(0,1)
if __name__=='__main__':gate()
