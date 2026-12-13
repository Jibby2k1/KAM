import sys,glob,csv
from pathlib import Path
sys.path.insert(0,str(Path('../coordinate-paths/sign').resolve()))
from jac import *
root=Path('../coordinate-paths/sign')
@t.no_grad()
def estimate(path):
 model,seed,a=path.name.split('.')[0].split('-')
 state,mu,L,u,hs=t.load(path,map_location='cpu',weights_only=True)
 m=make(192,model,int(seed),'cpu')
 if a=='F':m.flag=t.nn.Parameter(t.zeros(192))
 m.load_state_dict(state);m=m.double().requires_grad_(False)
 ref=np.load('../xpiecespectrum-v1/'+path.name[:-3]+'.npy')[:,:,3]
 w=t.linalg.solve_triangular(L.T,u[:,None],upper=True).flatten();w=w/w.norm()
 rows=[]
 for j,panel in enumerate(hs):
  matrices=[]
  for i,h in enumerate(panel.double()):
   x=h[-1];p=local(m,h)(x).softmax(0)
   derivative=jac(m,h)
   J=derivative-p@derivative
   G=J.T@(p[:,None]*J)
   H=L.T@G@L
   np.testing.assert_allclose((u@H@u).item(),ref[j,i],rtol=1e-8,atol=1e-10)
   matrices.append(t.stack([H,G]).numpy())
  for metric,vec,arr in zip(['white','raw'],[u.numpy(),w.numpy()],np.stack(matrices,1)):
   pooled=arr.sum(0)
   np.savez(path.name+str(j)+metric+'.npz',pooled=pooled,vec=vec,L=L.numpy())
   eig,U=np.linalg.eigh(arr)
   assert eig.min()>-1e-8
   eig=eig[:,::-1].clip(0)
   align=(U[:,:,::-1].transpose(0,2,1)@vec)**2
   f=(eig*align).sum(1)
   np.testing.assert_allclose(f.sum(),vec@pooled@vec,rtol=1e-8)
   frac=eig/eig.sum(1,keepdims=True)
   eff=np.exp(-(frac*np.log(frac.clip(1e-35))).sum(1))
   pr=1/(frac*frac).sum(1)
   rng=np.random.default_rng(48347)
   rnd=rng.normal(size=(256,192));rnd/=np.linalg.norm(rnd,axis=1)[:,None]
   null=((rnd@pooled)*rnd).sum(1)*192/eig.sum()
   row=dict(model=model,arm=a,source=['XSum','arXiv'][j],metric=metric,trace=eig.sum()/64,maximum=eig[:,0].mean(),reader=f.mean(),concentration=eig[:,0].sum()/eig.sum(),efficiency=f.sum()/eig[:,0].sum(),ratio=192*f.sum()/eig.sum(),perp=191*f.sum()/(eig.sum()-f.sum()),erank=eff.mean(),participation=pr.mean(),min_top_gap=(eig[:,0]-eig[:,1]).min(),random95=np.quantile(null,.95),randommax=null.max())
   for k in [1,4,16]:
    row['alignment'+str(k)]=align[:,:k].sum(1).mean()
    row['energy'+str(k)]=(eig[:,:k]*align[:,:k]).sum()/f.sum()
    row['trace'+str(k)]=eig[:,:k].sum()/eig.sum()
   rows.append(row)
 return rows
if __name__=='__main__':
 t.set_num_threads(1)
 for path in sorted(root.glob(sys.argv[1]+'*.npz.pt')):
  rows=estimate(path)
  with open(path.name+'.repeat','w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
  print(path.name,flush=True)
