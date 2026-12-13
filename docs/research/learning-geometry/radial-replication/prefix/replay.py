from pathlib import Path
import numpy as np,hashlib,json,ast
steps=(0,32,128,512,1024,1536,2048)
keys=['init','head','trace','rows']+[f'dev{j}' for j in steps]
def names(i):
 s,o=49201+i%6,i//6
 return [f'{a}-{seed}-{o}-L.npz' for a,seed in [('dot',s),('radial',s),('ldot',s),('lradial',s),('prefix',s)]]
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
 assert sorted(ids)==list(range(24)) and len(list(r.glob('*.npz')))==120
 old=Path('../xpiececontextcross-v1/receipts')
 for i in range(24):
  *models,c=names(i)
  for f in models:
   with read(old/f) as src,read(r/f) as now:
    assert set(src.files)==set(now.files)
    for k in src.files:
     x,y=src[k],now[k]
     assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(i,f,k)
  with read(r/c) as z:
   a=z['peak']
   assert a.shape==(4,) and (a[:2]>1e-6).all() and (a[2:]==0).all()
 print('Verified all 96 archived models, dev calibration, training curves, held scores and 24 prefix controls.',len(jobs),'jobs',seconds,'L4 seconds')
def load():
 gate()
 rows=[]
 for i in range(24):
  with read(Path('receipts')/names(i)[-1]) as z:rows.append(z['scores'])
 return np.stack(rows).reshape(4,6,4,3,1557,8,3).swapaxes(0,1)
if __name__=='__main__':gate()
