from pathlib import Path
import numpy as np,hashlib,json,ast
steps=(0,32,128,512,1024,1536,2048)
keys=['init','head','trace','rows']+[f'dev{j}' for j in steps]
def cell(i):
 return ('dot','radial')[i%2],49201+i//2%6 if i<48 else 46101,i//12 if i<48 else 0
def name(i):
 a,b,c=cell(i)
 return f'{a}-{b}-{c}-L.npz'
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
 assert sorted(ids)==list(range(50)) and len(list(r.glob('*.npz')))==50
 # Original references are checked before reading any new scores.
 for i in [48,49]:
  arch,seed,order=cell(i)
  old=f'{arch}-{seed}-L.npz'
  with read(r/name(i)) as new:
   for root,section in [('xpiecegenre-v1',slice(0,1024)),('xpiececityteacher-v1',slice(1024,None))]:
    with read(Path('..')/root/'receipts'/old) as ref:
     for k in keys:
      a,b=ref[k],new[k]
      assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),(i,k)
     for step in steps:
      a,b=ref[f'score{step}'][:,:16],new[f'score{step}'][section]
      assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),(i,step,np.max(np.abs(a-b)))
 epochs={}
 for order,pair in enumerate([(47001,47002),(49211,49212),(49213,49214),(49215,49216)]):
  hashes=[]
  for s in pair:
   a=np.random.Generator(np.random.PCG64(s)).permutation(32768)
   np.testing.assert_array_equal(np.sort(a),np.arange(32768))
   hashes.append(digest(a.astype('<i8')))
  epochs[order]=hashes
 assert len(set(sum(epochs.values(),[])))==8
 starts={};trajectories=set();probe=[]
 for i in range(50):
  with read(r/name(i)) as data:
   arch,seed,order=cell(i)
   assert list(data['epochs'])==epochs[order]
   v=(str(data['init']),str(data['head']),str(data['trace'][0]))
   assert starts.setdefault(seed,v)==v
   trajectories.add(str(data['trace'][-1]))
   rows=data['rows']
   assert rows.shape==(2048,7) and np.isfinite(rows).all()
   if i<48:
    for j in range(0,2048,128):
     probe.append([arch,seed,order,j+128,*rows[j:j+128].mean(0)])
 assert len(trajectories)==50 and len({s[0] for s in starts.values()})==7
 import csv
 with open('probe.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow('arch seed order step train_loss probe_loss probe_accuracy cosine grad_norm probe_grad_norm scaled_ratio'.split());w.writerows(probe)
 print('Verified two original training, dev and panel replays, all initial states and order hashes before new score access.',len(jobs),'jobs',seconds,'L4 seconds')
def load():
 gate()
 data=[]
 for i in range(48):
  with read(Path('receipts')/name(i)) as d:
   data.append(np.stack([d[f'score{j}'] for j in steps]))
 v=np.stack(data).reshape(4,6,2,7,1557,16).transpose(2,1,0,3,4,5)
 assert np.isfinite(v).all()
 for j in range(1,4):np.testing.assert_array_equal(v[:,:,0,0],v[:,:,j,0])
 for a,b,c in [(0,1,8),(1,3,7),(7,14,15)]:np.testing.assert_allclose(v[...,a],v[...,b]+v[...,c],atol=1e-11,rtol=0)
 return v
if __name__=='__main__':gate()
