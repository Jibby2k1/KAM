from pathlib import Path
import numpy as np,json
panels=['fineweb','c4','arxiv','pubmed']
labels=['native','matched','compact','letters','format','other']
modes=['ordinary','fixed','exposure','permutation','refit']
def hashes(p):return {(int(i),int(j)):h for i,j,h in map(str.split,p.read_text().splitlines())}
def load(arm,i):
 name=f'{arm}{12001+i}.npz'
 task=i+(arm=='radial')*9
 h=hashes(Path(f'receipts/slurm-55391167_{task}.out'))
 o=hashes(Path(f'../xbyte-marginal-v1/receipts/slurm-55387327_{task}.out'))
 assert len(h)==6 and all(o[k]==v for k,v in h.items())
 with np.load('receipts/'+name) as f,np.load('../xbyte-marginal-v1/receipts/'+name) as old,np.load('../xbyte-spacing-v1/receipts/'+name) as edits:
  result=[];bt=[]
  for step in (128,512):
   scores=[]
   for m in [0,5]:
    a=f[f'e{m}_{step}']
    b=f[f'b{m}_{step}']
    assert (b>.6).all() and (b<1.4).all()
    bt.append(b)
    assert np.isfinite(a).all()
    shape=a.shape[:-1]
    assert shape==(4,2,2,576,5)
    c=a[...,0];s=a[...,1:].reshape(*shape,2,-1,4)
    np.testing.assert_allclose(a[:,:,:,:,1:4].sum(4),a[:,:,:,:,0],atol=.001)
    if step==512:
     np.testing.assert_allclose(s[:,:,0,:,0,:,0,0],old[f'm{m}'][...,:2],rtol=2e-6,atol=.0002)
     np.testing.assert_allclose(s[:,:,1,:,0,:,0,0],edits[f'e{m}'][:,1],rtol=2e-6,atol=.0002)
     np.testing.assert_array_equal(b,old[f't{m}'])
    scores.append(s)
   s=np.concatenate(scores,axis=-2)
   # all three redistributions must preserve conditional loss
   within=s[...,0]-s[...,1]
   assert np.max(abs(within[...,:4]-within[...,0:1]))<.001
   result.append(np.stack([s[:,:,edit,:,idx] for edit,idx in [(0,0),(0,4),(1,0),(0,1),(0,2),(0,3)]],axis=2))
   counts=np.stack([c[:,:,edit,:,idx] for edit,idx in [(0,0),(0,4),(1,0),(0,1),(0,2),(0,3)]],axis=2)
  return np.stack(result),counts,np.array(bt)
def study(arm):
 rng=np.random.default_rng(81722)
 counts=None;tot=[];temperatures=[];parts=[]
 for i in range(9):
  z,c,t=load(arm,i)
  if counts is None:counts=c
  else:np.testing.assert_array_equal(c,counts)
  tot.append(z.sum(4));temperatures.append(t)
  # panels, encoding, slice, groups, model
  s=z[1,:,:,:3,:,1,:,0]
  parts.append(s[...,:3]-s[...,4:5])
 denom=counts.sum(-1)
 assert np.all(denom>0)
 metrics=np.array(tot)/denom[None,None,:,:,:,None,None,None]
 byte=np.stack([np.load(n+'-edit.npz')['actual'][1].reshape(576,4).sum(1) for n in ['../xbyte-spacing-v1/'+p for p in panels]])*np.log(2)
 den=counts[:,:,:3].copy();den[:,:,2]=byte[:,None,:]
 compact=np.array(tot)[:,:,:,:,2,:,:,:2]/byte.sum(-1)[None,None,:,None,None,None,None]
 num=np.array(parts)
 tests=[]
 for p,n in enumerate(panels):
  seeds=(num[:,p].sum(3)/den[p].sum(-1)[None,:,:,None]).mean(1)
  v=np.concatenate([num[:,p].mean(0),den[p,...,None]],axis=-1).transpose(2,0,1,3).reshape(576,-1)
  draws=[]
  for _ in range(200):
   w=np.zeros((200,576))
   np.add.at(w,(np.arange(200)[:,None],rng.integers(576,size=(200,576))),1)
   a=(w@v).reshape(200,2,3,4)
   draws.append((a[...,:3]/a[...,3:]).mean(1))
  lo,hi=np.quantile(np.concatenate(draws),[.025/72,1-.025/72],axis=0)
  passed=(lo>0)&(seeds.min(0)>0)
  print(arm,n,passed.sum(),'of 9',np.round(seeds.mean(0)*1000,3),flush=True)
  tests.append(dict(panel=n,seeds=seeds.tolist(),lower=lo.tolist(),upper=hi.tolist(),passed=passed.tolist()))
 return dict(tests=tests,counts=denom.tolist(),metrics=metrics.tolist(),temperatures=np.array(temperatures).tolist(),compact=compact.tolist())
if __name__=='__main__':
 d={a:study(a) for a in ['dot','radial']}
 Path('results.json').write_text(json.dumps(d))
