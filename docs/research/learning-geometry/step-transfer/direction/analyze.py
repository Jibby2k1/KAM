from pathlib import Path
from glob import glob
import numpy as np,json
def read():
 rows=[];norms=[]
 old=Path('../xstep-forward-v1/receipts')
 for j in range(18):
  stem=['dot','radial'][j//9]+str(12001+j%9)+'.npz'
  def log(root):
   paths=list(Path(root).glob(f'slurm-*_{j}.out'))
   assert len(paths)==1
   return paths[0].read_text().strip().splitlines()
  assert log('receipts')==log(old) and len(log(old))==3
  with np.load('receipts/'+stem) as f:
   np.testing.assert_array_equal(f['perm'],np.random.default_rng(8711).permutation(16384))
   np.testing.assert_array_equal(f['ids'],np.random.default_rng(72915).permutation(576)[:384].reshape(48,8))
   x=f['rows'];n=f['norms']
  assert x.shape==(48,10,3,6) and np.isfinite(x).all() and np.isfinite(n).all()
  np.testing.assert_allclose(x[...,0]-x[...,1],x[...,3],atol=1e-10)
  np.testing.assert_allclose(x[:,0,:2],np.load(old/stem)['rows'][128::8,4:16].reshape(48,2,6),atol=1e-10,rtol=1e-9)
  np.testing.assert_array_equal(x[...,4:],np.repeat(x[:,:1,:,4:],10,axis=1))
  rows.append(x);norms.append(n)
 return np.array(rows).reshape(2,9,48,10,3,6),np.array(norms).reshape(2,9,48,10,3)
names=['AdamW','Gradient','Moment','Scaled gradient','History','Stale history','Tensor-matched gradient','Current part','Carried part','Decay']
effects=['Momentum','Diagonal','Current','Recency']
if __name__=='__main__':
 x,n=read()
 print('max norm error',abs(n[:,:,:,:7,0]-1).max())
 np.testing.assert_allclose(n[:,:,:,:7,0],1,atol=1e-4)
 v=x[...,[0,1,3]]*1000
 means=v.mean((1,2))
 diff=v[:,:,:,[0,0,0,4],1:]-v[:,:,:,[3,2,4,5],1:]
 assert diff.shape==(2,9,48,4,2,3)
 raw=diff[...,2].mean(2)
 block=diff[...,2].mean(1).reshape(2,12,4,4,2).mean(2).transpose(1,0,2,3)
 weights=np.zeros((20000,12))
 np.add.at(weights,(np.arange(20000)[:,None],np.random.default_rng(51432).integers(12,size=(20000,12))),1/12)
 boot=(weights@block.reshape(12,16)).reshape(-1,2,4,2)
 low=np.quantile(boot,.05/16,axis=0)
 drop=(block.sum(0)-block)/11
 passed=(low>0)&(raw.min(1)>0)
 print('passed',passed, 'claims',passed.all((0,2)))
 current=.5*((v[:,:,:,7]-v[:,:,:,9])+(v[:,:,:,0]-v[:,:,:,8]))
 carried=.5*((v[:,:,:,8]-v[:,:,:,9])+(v[:,:,:,0]-v[:,:,:,7]))
 np.testing.assert_allclose(current+carried+v[:,:,:,9],v[:,:,:,0],atol=1e-10)
 summary=dict(means=means,contrasts=diff.mean((1,2)),lo=low,minseed=raw.min(1),passed=passed,dropmin=drop.min(0),dropmax=drop.max(0),current=current.mean((1,2)),carried=carried.mean((1,2)),cos=n[...,2].mean((1,2)),ratio=n[...,0].mean((1,2)))
 for k in ['means','lo','minseed','current','carried']:print(k,np.round(summary[k],4))
 Path('results.json').write_text(json.dumps({k:a.tolist() for k,a in summary.items()},indent=2))
 np.savez_compressed('scores.npz',x=x,n=n,boot=boot,raw=raw)
