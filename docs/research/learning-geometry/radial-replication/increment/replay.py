from pathlib import Path
import numpy as np,hashlib,json,ast
steps=(0,32,128,512,1024,1536,2048)
keys=['init','head','trace','rows']+[f'dev{j}' for j in steps]
def names(i):
 s,o=49201+i%6,i//6
 return [f'{a}-{seed}-{o}-L.npz' for a,seed in [('dot',s+200),('dot',s),('radial',s),('mixture',s)]]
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
 assert sorted(ids)==list(range(24)) and len(list(r.glob('*.npz')))==96
 initials={}
 for i in range(24):
  a,d,z,m=names(i)
  for f in (d,z):
   with read(Path('../xpieceordercross-v1/receipts')/f) as src,read(r/f) as now:
    assert set(src.files)==set(now.files)
    for k in src.files:
     x,y=src[k],now[k]
     assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(i,f,k)
  with read(r/a) as anchor, read(r/d) as dot:
   assert str(anchor['init'])!=str(dot['init'])
   assert initials.setdefault(i%6,str(anchor['init']))==str(anchor['init'])
   np.testing.assert_array_equal(anchor['epochs'],dot['epochs'])
   assert anchor['rows'].shape==(2048,7) and np.isfinite(anchor['rows']).all()
 assert len(set(initials.values()))==6
 print('Verified 48 archived fits and 24 matched anchor schedules before mixture access.',len(jobs),'jobs',seconds,'L4 seconds')
def load():
 gate()
 r=Path('receipts')
 data=[]
 for i in range(24):
  a,d,z,m=names(i)
  with read(r/m) as f:rec={k:f[k] for k in f.files}
  for path,col in [(a,1),(d,3),(z,4)]:
   with read(r/path) as fitted:
    v=fitted['score2048']
    for ref in range(2):
     np.testing.assert_allclose(rec['losses'][ref,:,col],v[:,1],atol=1e-10,rtol=0)
     np.testing.assert_allclose(rec['rare_losses'][ref,:,col],v[:,10],atol=1e-10,rtol=0)
  if i==0:
   with read(Path('../xpiecegenre-v1/receipts/dot-46101-L.npz')) as f:
    np.testing.assert_allclose(rec['losses'][0,:1024,0],f['count'][:,0],atol=1e-10,rtol=0)
  else:
   np.testing.assert_allclose(rec['losses'][:,:,0],data[0]['losses'][:,:,0],atol=1e-11,rtol=0)
  data.append(rec)
 return {k:np.stack([a[k] for a in data]).reshape(4,6,*data[0][k].shape).swapaxes(0,1) for k in data[0]}
if __name__=='__main__':gate()
