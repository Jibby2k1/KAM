import numpy as np,json
from pathlib import Path
def read():
 rows=[];norms=[];losses=[]
 for j in range(18):
  name=['dot','radial'][j//9]+str(12001+j%9)+'.npz'
  p=list(Path('receipts').glob(f'slurm-*_{j}.out'))
  assert len(p)==1
  logs=p[0].read_text().splitlines()
  ref=Path(f'../xbyte-supervision-v1/receipts/slurm-55386078_{j}.out').read_text().splitlines()
  assert len(logs)==16 and [logs[i] for i in (0,1,3)]==ref[:3]
  for k in range(4):
   for idx in [0,1]:assert logs[4*k+idx].split()[1:]==logs[idx].split()[1:]
  with np.load('receipts/'+name) as f:
   y=np.array([[f[f's{k}_{step}'] for step in [256,512]] for k in range(4)])
   norm=np.array([f[f'norm{k}'] for k in range(4)])
   loss=np.array([f[f'loss{k}'] for k in range(4)])
  np.testing.assert_array_equal(loss[:,:128],np.repeat(loss[:1,:128],4,axis=0))
  np.testing.assert_array_equal(norm[0,:,:,0],norm[3,:,:,0])
  orig=np.load('../xbyte-supervision-v1/receipts/'+name)['m0j512'][:,768:]
  b=np.stack([orig[:,:,10:12],orig[:,:,13:15]],1).reshape(4,2,576,4,2).sum(3)
  np.testing.assert_allclose(b,y[0,1],atol=1e-4,rtol=1e-6)
  rows.append(y);norms.append(norm);losses.append(loss)
 x=np.array(rows).reshape(2,9,4,2,4,2,576,2)
 n=np.array(norms).reshape(2,9,4,384,-1,3)
 loss=np.array(losses).reshape(2,9,4,512)
 assert np.all(x[...,1]>0) and (x[...,1]==x[0,0,0,0,...,1]).all()
 for i in range(4):
  target,actual,grad=np.moveaxis(n[:,:,i],-1,0)
  eps=(np.linalg.norm(actual-target,axis=-1) if i!=2 else abs(np.linalg.norm(actual,axis=-1)-np.linalg.norm(target,axis=-1)))/np.linalg.norm(target,axis=-1)
  print('norm relative error, zero tensors',i,eps.max(),(grad==0).sum())
  assert eps.max()<1e-4
 return x,n,loss
if __name__=='__main__':
 x,n,l=read()
 tot=x.sum(-2)
 rates=(tot[...,0]/tot[...,1]).mean(-1)
 domain=rates.reshape(2,9,4,2,2,2).mean(-1)
 gain=domain[:,:,0,1]-domain[:,:,1,1]
 z=x[:,:,0,1,...,0].mean(1)-x[:,:,1,1,...,0].mean(1)
 cols=np.concatenate([z,x[:1,0,0,1,...,1]],axis=0).transpose(1,3,0,2).reshape(4,576,6)
 rng=np.random.default_rng(245618);samples=[]
 for _ in range(100):
  w=np.zeros((4,200,576))
  np.add.at(w,(np.arange(4)[:,None,None],np.arange(200)[None,:,None],rng.integers(576,size=w.shape)),1)
  z=(w@cols).reshape(4,200,3,2)
  samples.append((z[:,:,:2]/z[:,:,2:]).mean(-1).reshape(2,2,200,2).mean(1).transpose(1,2,0))
 draws=np.concatenate(samples)
 low=np.quantile(draws,.0125,axis=0)
 ok=(gain.mean(1)>=.005)&(low>0)&(gain.min(1)>0)
 print('rates',rates.mean(1)[:,:,1])
 print('gain',gain.mean(1),'worst',gain.min(1),'low',low,'pass',ok)
 d=dict(rates=rates.mean(1),domain=domain.mean(1),gain=gain.mean(1),worst=gain.min(1),low=low,passed=ok,steps=np.linalg.norm(n[...,1],axis=-1).sum(-1).mean(1))
 Path('results.json').write_text(json.dumps({k:v.tolist() for k,v in d.items()},indent=2))
 np.savez_compressed('aggregate.npz',rates=rates,domain=domain,norm=n,loss=l,draws=draws,gain=gain)
