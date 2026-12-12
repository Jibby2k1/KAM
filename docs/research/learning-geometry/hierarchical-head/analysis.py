from pathlib import Path
import numpy as np,json
panels=['fineweb','c4','arxiv','pubmed']
spec=['frozen','exposure','intercept','group','group+hist','random','random+hist','token','token+hist']
others=[0,1,2,3,5,6,7,8]
def run(arm):
 metrics=[];nums=[];geometry=[];beta=[];progress=[]
 for i in range(9):
  j=i+9*(arm=='radial')
  logs=Path(f'receipts/slurm-55392474_{j}.out').read_text().splitlines()
  ref=Path(f'../xbyte-output-v1/receipts/slurm-55391167_{j}.out').read_text().splitlines()
  for k in (0,1):assert logs[k].split()[-1]==ref[k].split()[-1]
  name=f'{arm}{12001+i}.npz'
  with np.load('receipts/'+name) as f,np.load('../xbyte-output-v1/receipts/'+name) as prev:
   a=f['scores'];assert a.shape==(4,2,2,576,2,37) and np.isfinite(a).all()
   assert f['train'].shape==(384,7)
   g=np.stack([f[f's{j}'] for j in [128,192,320,512]])
   assert np.max(np.abs(g[0]))==0
   np.testing.assert_allclose(g[:,:3,0],g[:,:3,1],atol=1e-7)
   geometry.append(g)
   y=np.stack([a[:,:,0,:,0],a[:,:,1,:,0],a[:,:,0,:,1]],2)
   count=y[...,0];z=y[...,1:].reshape(4,2,3,576,9,4)
   baseline=prev['e0_128']
   for k,sl in enumerate([0,0,4]):
    b=baseline[:,:,int(k==1),:,sl]
    np.testing.assert_allclose(count[:,:,k],b[...,0],atol=1e-4)
    np.testing.assert_allclose(z[:,:,k,:,:2,:3],b[...,17:33].reshape(4,2,576,4,4)[...,[0,2],:][...,:3],rtol=1e-6,atol=.0001)
   cond=z[...,0]-z[...,1]
   assert np.max(np.abs(cond[...,:5]-cond[...,:1]))<.001
   den=count.copy()
   for p,n in enumerate(panels):
    den[p,:,1]=np.load('../xbyte-spacing-v1/'+n+'-edit.npz')['actual'][1].reshape(576,4).sum(1)*np.log(2)
   if i>0:np.testing.assert_allclose(den,den0)
   den0=den
   result=z.sum(3)/count.sum(3)[...,None,None]
   result[:,:,1,:,:2]=z[:,:,1,:,:,:2].sum(2)/den[:,:,1].sum(2)[...,None,None]
   result[:,:,1,:,3]=z[:,:,1,:,:,3].sum(2)/den[:,:,1].sum(2)[...,None]
   metrics.append(result)
   nums.append(z[:,:,:2,:,:,0][...,others]-z[:,:,:2,:,4:5,0])
   full=prev['e0_512'][:,:,0,:,0]
   progress.append(full[...,17].sum(2)/full[...,0].sum(2))
   beta.append(prev['b0_128'])
 v=np.mean(nums,0)
 seed=np.array(nums).sum(4)/den[None,:,:,:2].sum(4)[...,None]
 seed=seed.reshape(9,2,2,2,2,8).mean((2,3))
 rng=np.random.default_rng(90517)
 rows=[]
 for d in range(2):
  pair=slice(d*2,d*2+2)
  z=np.concatenate([v[pair],den[pair,:,:2,:,None]],-1).transpose(0,3,1,2,4).reshape(2,576,-1)
  boot=[]
  for _ in range(200):
   w=np.zeros((2,200,576))
   np.add.at(w,(np.arange(2)[:,None,None],np.arange(200)[None,:,None],rng.integers(576,size=(2,200,576))),1)
   r=(w@z).reshape(2,200,2,2,9)
   boot.append((r[...,:8]/r[...,8:]).mean((0,2)))
  lo,hi=np.quantile(np.concatenate(boot),[.025/64,1-.025/64],axis=0)
  passed=(lo>0)&(seed[:,d].min(0)>0)
  rows.append(dict(seeds=seed[:,d].tolist(),lo=lo.tolist(),hi=hi.tolist(),passed=passed.tolist()))
  print(arm,d,passed.sum(),'of 16',np.round(1000*seed[:,d].mean(0),3),flush=True)
 return dict(rows=rows,metrics=np.array(metrics).tolist(),trajectory=np.array(geometry).tolist(),beta=np.array(beta).tolist(),full=np.array(progress).tolist())
if __name__=='__main__':
 results={a:run(a) for a in ('dot','radial')}
 Path('results.json').write_text(json.dumps(results))
