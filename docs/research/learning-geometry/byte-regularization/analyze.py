import json,numpy as np
from pathlib import Path
panels=['FineWeb','C4','arXiv','PubMed']
modes=['ordinary','roll','histogram','IID','uniform byte','intact histogram','intact roll','uniform token']
def logs(path):
 return {(int(m),int(j)):h for m,j,h in map(str.split,path.read_text().splitlines())}
def load(arm):
 scores=[];temps=[];geom=[]
 for i in range(9):
  j=i+9*(arm=='radial')
  new=logs(Path(f'receipts/slurm-55387327_{j}.out'))
  old=logs(Path(f'../xbyte-supervision-v1/receipts/slurm-55386078_{j}.out'))
  assert len(new)==24
  for (m,t),h in new.items():
   if not t or m<2:assert old[min(m,1),t]==h,(j,m,t)
  with np.load(f'receipts/{arm}{12001+i}.npz') as z:
   scores.append(np.stack([z[f'm{m}'] for m in range(8)]))
   temps.append(np.stack([z[f't{m}'] for m in range(8)]))
   geom.append(np.stack([[z[f'g{m}_{t}'] for t in [0,128,512]] for m in range(8)]))
  with np.load(f'../xbyte-supervision-v1/receipts/{arm}{12001+i}.npz') as z:
   for m in [0,1]:
    a=z[f'm{m}j512'][:,768:,[10,13]].transpose(0,2,1).reshape(4,2,576,4).sum(-1)
    np.testing.assert_allclose(scores[-1][m,...,0],a,atol=1e-6,rtol=1e-7)
 scores=np.array(scores);temps=np.array(temps)
 assert scores.shape==(9,8,4,2,576,4)
 assert (temps>.6).all() and (temps<1.4).all(),(temps.min(),temps.max())
 assert (scores[...,3]==scores[0,0,:,:, :,3]).all()
 return scores,temps,np.array(geom)
def contrasts(a):
 # draws, modes, panels, encodings, metrics
 b=a.mean(3);c=b[:,:,2:].mean(2)
 return np.stack([c[:,0,0]-c[:,1,0],c[:,0,1]-c[:,1,1]]+[c[:,i,1]-c[:,2,1] for i in [0,1,3,4,5,7]]+[b[:,2,p,1]-b[:,0,p,1] for p in (0,1)],1)
def ratio(x):return x[...,:3]/x[...,3:]
def process(arm):
 x,b,g=load(arm)
 raw=ratio(x.sum(-2))
 seeds=contrasts(raw)
 labels=['roll raw','roll calibrated','hist calibrated','hist vs roll','hist vs IID','hist vs uniform byte','hist vs intact hist','hist vs uniform token','FineWeb cost','C4 cost']
 rng=np.random.default_rng(48671)
 draws=[]
 v=x.mean(0).transpose(1,3,0,2,4).reshape(4,576,-1)
 for _ in range(100):
  w=np.zeros((4,200,576))
  np.add.at(w,(np.arange(4)[:,None,None],np.arange(200)[None,:,None],rng.integers(576,size=(4,200,576))),1)
  t=(w@v).reshape(4,200,8,2,4).transpose(1,2,0,3,4)
  draws.append(contrasts(ratio(t)))
 lo,hi=np.quantile(np.concatenate(draws),[.025/20,1-.025/20],axis=0)
 tests=[]
 for i,label in enumerate(labels):
  passed=(hi[i]<.002 if i>=8 else lo[i]>-.003 and hi[i]<.003 if i in [3,4] else lo[i]>0 and (i>=2 or seeds[:,i].min()>0))
  print(arm,label,*np.round([seeds[:,i].mean(),lo[i],hi[i]],6),passed)
  tests.append(dict(label=label,avg=seeds[:,i].mean(),lo=lo[i],hi=hi[i],passed=bool(passed),values=seeds[:,i].tolist()))
 print('temperatures',b.min(),b.max(),'gradient',g[:,0].mean(0))
 return dict(tests=tests,metrics=raw.tolist(),beta=b.tolist(),geometry=g.tolist())
if __name__=='__main__':
 results={a:process(a) for a in ['dot','radial']}
 Path('scores.json').write_text(json.dumps(results,indent=1))
