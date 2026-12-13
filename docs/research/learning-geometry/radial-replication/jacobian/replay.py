from pathlib import Path
import numpy as np,hashlib,json,ast
steps=(0,32,128,512,1024,1536,2048)
keys=['init','head','trace','rows']+[f'dev{j}' for j in steps]
def names(i):
 s,o=49811+i%6,i//6
 return [f'{a}-{s}-{o}-L.npz' for a in ('ssdot','ssradial','ccdot','ccradial','scdot','scradial','csdot','csradial')]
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
 old=Path('../xpiecesubtract-v1/receipts')
 for i in range(24):
  files=names(i)
  for j,f in enumerate(files):
   with read(r/f) as z:
    if j<4:
     with read(old/f[1:]) as prev:
      for k in prev.files:
       x,y=prev[k],z[k]
       assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),(i,f,k)
    else:
     with read(r/files[j%2]) as ref:
      for k in ('shared','head','epochs','dev0','score0','gram0'):
       np.testing.assert_array_equal(z[k],ref[k])
    assert z['alt'].shape==(1024,16) and z['grads'].shape==(2048,6)
    for t in steps:
     g=z[f'gram{t}']
     assert g.shape==(2,32,32) and np.isfinite(g).all()
 print('Verified 96 original model records including all 48 single-layer patch sets. Matched all 96 crossed starts.',len(jobs),'jobs',seconds,'L4 seconds')
def load():
 gate()
 x=np.empty((6,4,2,2,2,2,1024,3))
 y=np.empty((6,4,2,5,1024))
 for i in range(24):
  for j,f in enumerate(names(i)):
   k=(i%6,i//6,j%2)
   a,b=('ss','cc','sc','cs')[j//2]
   with read(Path('receipts')/f) as z:
    for e in ('s','c'):
     x[k+(int(a=='c'),int(b=='c'),int(e=='c'))]=z['score2048' if a==e else 'alt'][:,[1,3,2]]
    if j<2:y[k]=np.stack([z['score2048'][:,1],*z['patches'][:,0],z['both'],z['bothsham']])
 return x,y
if __name__=='__main__':gate()
