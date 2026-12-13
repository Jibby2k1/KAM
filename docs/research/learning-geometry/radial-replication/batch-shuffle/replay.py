from pathlib import Path
import numpy as np,hashlib,json,ast
steps=(0,32,128,512,1024,1536,2048)
keys=['init','head','trace','rows']+[f'dev{j}' for j in steps]
def cell(i):
 return ('dot','radial')[i%2],49201+i//2%6,i//12%4
def name(i):
 a,b,c=cell(i)
 return f"{a}-{b}-{c}-{'IEL'[i//48]}.npz"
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
  assert (r/f'slurm-{job}.out').read_text().splitlines()==[name(i)+' complete' for i in runs]
 assert sorted(ids)==list(range(144)) and len(list(r.glob('*.npz')))==144
 import schedules
 # Verify the control arm first, including bitwise agreement of all previous scores.
 def same(a,b):
  assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
 def verify_schedule(d,i):
  arm='IEL'[i//48]
  x,h,f=schedules.schedule(cell(i)[2],arm)
  assert d['epochs'].tolist()==h and str(d['relative'])==f and str(d['schedule'])==schedules.digest(x)
 for i in range(48):
  old=Path('../xpieceordercross-v1/receipts')/name(i).replace('-I.npz','-L.npz')
  with read(old) as src,read(r/name(i)) as d:
   assert set(src.files)==set(keys+['epochs']+[f'score{j}' for j in steps])
   for k in src.files:same(src[k],d[k])
   verify_schedule(d,i)
 print('All 48 identity trajectories, calibration records and prior scores match exactly.')
 for i in range(48,144):
  limit=128 if i<96 else 640
  with read(r/name(i%48)) as src,read(r/name(i)) as d:
   verify_schedule(d,i)
   for k in ['init','head']:same(src[k],d[k])
   same(src['rows'][:limit],d['rows'][:limit])
   if i>=96:same(src['pre640'],d['pre640'])
   for j,step in enumerate(steps):
    if step<=limit:
     same(src['trace'][j:j+1],d['trace'][j:j+1])
     for key in ('dev','score'):same(src[f'{key}{step}'],d[f'{key}{step}'])
 print('All 96 shared histories and intervention schedules passed before outcome access.',len(jobs),'jobs',seconds,'L4 seconds')
def load():
 gate()
 data=np.empty((144,7,1557,16),dtype=np.float64)
 for i in range(144):
  with read(Path('receipts')/name(i)) as d:
   for j,step in enumerate(steps):
    x=d[f'score{step}']
    assert x.shape==(1557,16) and np.isfinite(x).all()
    data[i,j]=x
 return data.reshape(3,4,6,2,7,1557,16).transpose(0,3,2,1,4,5,6)
if __name__=='__main__':gate()
