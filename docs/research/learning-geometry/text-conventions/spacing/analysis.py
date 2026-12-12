from pathlib import Path
import numpy as np,json
from tapes import views
names=['fineweb','c4','arxiv','pubmed']
def hashes(path):
 return {(int(a),int(b)):h for a,b,h in map(str.split,path.read_text().splitlines())}
def load(arm):
 edits=[];scores={n:[] for n in names}
 for i in range(9):
  j=i+9*(arm=='radial')
  log=hashes(Path(f'receipts/slurm-55389877_{j}.out'))
  ref=hashes(Path(f'../xbyte-marginal-v1/receipts/slurm-55387327_{j}.out'))
  assert len(log)==6 and all(ref[k]==h for k,h in log.items())
  fn=f'{arm}{12001+i}.npz'
  with np.load('receipts/'+fn) as f,np.load('../xbyte-marginal-v1/receipts/'+fn) as old:
   e=f['e0']-f['e5']
   assert e.shape==(4,12,2,576,2)
   assert np.isfinite(e).all()
   edits.append(e.mean(2))
   for p,n in enumerate(names):
    z=f[n]
    np.testing.assert_allclose(z.sum(-1).reshape(2,576,4).sum(-1),old['m0'][p,:,:,1]-old['m5'][p,:,:,1],atol=1e-5)
    scores[n].append(z)
 return np.stack(edits)
def contrasts(z):
 w=z[:,:2].mean(1);s=z[:,2:].mean(1)
 gap=s[:,0]-w[:,0];compact=s[:,1]-w[:,1]
 return np.stack([w[:,2]-w[:,1],s[:,2]-s[:,1],gap-compact,.5*gap-compact,s[:,6]-s[:,5],s[:,4]-s[:,3]],1)
def evaluate(e):
 size=np.stack([np.load(n+'-edit.npz')['actual'].reshape(12,576,4).sum(2) for n in names])*np.log(2)
 rates=e.sum(3)/size.sum(2)[None,:,:,None]
 common=e.sum(3)/size.sum(2)[None,:,:1,None]
 seed=contrasts(rates)
 rng=np.random.default_rng(71591)
 v=np.concatenate([e.mean(0)[:,:,:,1],size],axis=1).transpose(0,2,1)
 boot=[]
 for _ in range(100):
  w=np.zeros((4,200,576))
  np.add.at(w,(np.arange(4)[:,None,None],np.arange(200)[None,:,None],rng.integers(576,size=(4,200,576))),1)
  z=w@v
  boot.append(contrasts((z[:,:,:12]/z[:,:,12:]).transpose(1,0,2)))
 lo,hi=np.quantile(np.concatenate(boot),[.025/12,1-.025/12],axis=0)
 passed=((lo>0)&(seed[:,:,1].min(0)>0))|((hi<0)&(seed[:,:,1].max(0)<0))
 print(np.round(np.column_stack([seed.mean(0),lo,hi,passed]),6))
 return dict(gains=rates.tolist(),common=common.tolist(),seeds=seed.tolist(),lo=lo.tolist(),hi=hi.tolist(),passed=passed.tolist())
if __name__=='__main__':
 d={arm:evaluate(load(arm)) for arm in ['dot','radial']}
 Path('results.json').write_text(json.dumps(d,indent=1))
