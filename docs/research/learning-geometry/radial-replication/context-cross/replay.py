from pathlib import Path
import numpy as np,hashlib,json,ast
steps=(0,32,128,512,1024,1536,2048)
keys=['init','head','trace','rows']+[f'dev{j}' for j in steps]
def names(i):
 s,o=49201+i%6,i//6
 return [f'{a}-{seed}-{o}-L.npz' for a,seed in [('dot',s+200),('dot',s),('radial',s),('ldot',s),('lradial',s),('context',s)]]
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
 assert sorted(ids)==list(range(24)) and len(list(r.glob('*.npz')))==144
 old=Path('../xpieceincrement-v1/receipts')
 weights=np.load('weights.npy')
 for i in range(24):
  a,d,z,ld,lz,c=names(i)
  for f in (a,d,z):
   with read(old/f) as src,read(r/f) as now:
    assert set(src.files)==set(now.files)
    for k in src.files:
     x,y=src[k],now[k]
     assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(i,f,k)
  for f in (d,z):
   with read(r/f) as full,read(r/('l'+f)) as local:
    for k in ('init','head','epochs'):np.testing.assert_array_equal(full[k],local[k])
    assert full['trace'][0]==local['trace'][0]
  with read(r/c) as result,read(old/c.replace('context','mixture')) as mix:
   assert float(result['weight'])==weights[i]==mix['weight'][0]
   audit=result['audit']
   assert audit.shape==(7,32) and (audit[3:]==0).all() and (audit[:3]>1e-6).all()
   assert np.isfinite(result['refit']).all()
   for j,f in enumerate((d,z)):
    with read(r/f) as full:
     np.testing.assert_allclose(result['scores'][0,0,j],full['score2048'][:,:5],atol=1e-10,rtol=0)
    np.testing.assert_allclose(result['scores'][1,0,j,:,1],mix['losses'][0,:,5+j],atol=1e-10,rtol=0)
 print('Verified 72 original trajectories and calibrations, all original standalone scores, 48 frozen blend losses and 24 reach audits before opening new comparisons.',len(jobs),'jobs',seconds,'L4 seconds')
def load():
 gate()
 r=Path('receipts')
 out=[]
 for i in range(24):
  a,d,z,ld,lz,c=names(i)
  with read(r/c) as data:
   scores=data['scores']
   assert scores.shape==(2,4,2,1557,5) and np.isfinite(scores).all()
   for j,f in enumerate([a,d,z,ld,lz]):
    with read(r/f) as fit:
     assert data['beta'][j]==fit['dev2048'][0]
     if j>2:np.testing.assert_allclose(scores[0,1,j-3],fit['score2048'][:,:5],atol=1e-10,rtol=0)
   out.append(scores)
 return np.stack(out).reshape(4,6,2,4,2,1557,5).transpose(2,3,4,1,0,5,6)
if __name__=='__main__':gate()
