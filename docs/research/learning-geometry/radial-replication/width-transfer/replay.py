from pathlib import Path
import numpy as np,hashlib,json,ast
steps=(0,32,128,512,1024,1536,2048)
keys=['init','head','trace','rows']+[f'dev{j}' for j in steps]
def names(i):
 s,o=50111+i%6,i//6
 return [f'{w}-{a}-{s}-{o}-L.npz' for w in (192,384) for a in ('ldot','lradial','ssdot','ssradial','ccdot','ccradial')]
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
 assert sorted(ids)==list(range(24)) and len(list(r.glob('*.npz')))==288
 for i in range(24):
  files=names(i)
  epochs=[np.random.default_rng(50121+i//6*2+j).permutation(32768) for j in range(2)]
  hashes=np.array([digest(e.astype('<i8')) for e in epochs])
  for j,f in enumerate(files):
   with read(r/f) as z:
    assert z['rows'].shape==(2048,7)
    assert z['count']==(1711998 if j<6 else 5191422)+(6 if j%6>=2 else 0)
    np.testing.assert_array_equal(z['epochs'],hashes)
    assert all(np.isfinite(z[k]).all() for k in z.files if z[k].dtype.kind=='f')
    assert z['score2048'].shape==(1024,16)
    if j%6>=2:
     with read(r/files[6*(j//6)+j%2]) as ref:
      assert z['shared']==ref['init']
      for k in ('head','dev0','score0','gram0'):
       np.testing.assert_array_equal(z[k],ref[k])
     assert z['alt'].shape==(1024,16)
     assert z['grads'].shape==(2048,6) and (z['scales'][0]==0).all()
     if j%6 in (2,3):
      a=z['sensitivity']
      assert a.shape==(1024,8) and (a[:,0]+1e-9>=a[:,1]).all() and (a[:,0]+1e-9>=a[:,3]).all()
 print('Verified 288 finite fits, all schedules, parameter counts, 192 matched starts, and 96 sensitivity records.',len(jobs),'jobs',seconds,'L4 seconds')
def load():
 gate()
 x=np.empty((6,4,2,2,5,1024,5))
 for i in range(24):
  for j,f in enumerate(names(i)):
   k=(i%6,i//6,j//6,j%2)
   with read(Path('receipts')/f) as z:
    x[k+((0,1,4)[j%6//2],)]=z['score2048'][:,:5]
    if j%6>=2:x[k+((2 if j%6<4 else 3),)]=z['alt'][:,:5]
 return x
if __name__=='__main__':gate()
