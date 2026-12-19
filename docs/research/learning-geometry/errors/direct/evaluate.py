from common import *
import time
def loss(z,p):
 return np.maximum(z,0)-p*z+np.log1p(np.exp(-np.abs(z)))
def moments(x,d):
 # Empirical plug-in using exact conditional residuals, includes diagonal.
 H=features(x)
 c=H.T@H/len(x)
 rank=np.trace(c)**2/(c*c).sum()
 gram2=((d@H*1./len(x))**2).sum(-1)
 # Compress by sign pattern before computing the independent Gaussian statistic.
 uniq,inv=np.unique(x,axis=0,return_inverse=True)
 inv=inv.reshape(-1)
 one=np.eye(len(uniq))[inv]
 k=np.exp((uniq@uniq.T-8)/4.)
 v=d@one/len(x)
 kg=((v@k)*v).sum(-1)
 assert np.min(kg)>-1.e-12
 g=np.bincount(inv)/len(x)
 rg=1/((g[:,None]*g[None,:])*k**2).sum()
 return gram2,kg,np.full_like(kg,rank),np.full_like(kg,rg)
def evaluate(j):
 fit=panel(j,0)
 with np.load(f'fits/{j}.npz') as f:par=f['theta'];rr=f['actual'];ratio=f['ratio']
 with np.load(f'cal/{j}.npz') as f:coef=f['coeff']
 out=[];sources={}
 for condition,r in [('reversed',.125),('familiar',.875)]:
  x,y,p,J,T=panel(j,2,r)
  u=x[:,0]*x[:,1];c=x[:,2];rare=(u!=c)
  assert rare.sum()>0
  view='main' if condition=='reversed' else 'usual'
  for idx,k in enumerate(steps):
   def get(x):
    raw=forecast(par[idx:idx+1],fit,x)[0]
    return raw,coef[idx,...,0,None]*raw+coef[idx,...,1,None]
   z0,z=get(x)
   xa=x.copy();xa[:,0]*=-1
   xn=x.copy();xn[:,-1]*=-1
   za=get(xa)[1];zn=get(xn)[1]
   np.testing.assert_array_equal(get(xa*np.array([-1]+[1]*7))[1],z)
   np.testing.assert_array_equal(get(xn*np.array([1]*7+[-1]))[1],z)
   p0=p[:,None,None,:];y0=y[:,None,None,:]
   pred=prob(z)
   res=p0-pred
   # Answer and first-slot losses are identical under the change of orientation.
   answer=np.where(T>0,p0,1-p0)
   nominal=loss(z,p0)
   assert np.max(abs(nominal-loss(z*T,answer)))<1.e-12
   m2,kg,rank,rg=moments(x,res)
   flat=lambda a:a.mean(-1)
   sign=np.sign(z)
   lA=loss(za,p0);lN=loss(zn,p0)
   base=loss(z0,p0)
   if k==96:
    for mode,arr in [('expected',nominal),('flipA',lA),('nuisance',lN),('rare',nominal*rare)]:
     sources[condition+'_'+mode]=arr.reshape(4,3,13,128,16).mean(-1)
    sources[condition+'_rareweight']=rare.reshape(128,16).mean(-1)
   # Gaussian residual similarity uses the same preassigned cross-source pairing as SP.
   obs=y0-pred;pair=obs-np.roll(obs,16,axis=-1)
   vals=dict(nll=flat(nominal),raw=flat(base),sample=flat(loss(z,y0)),ppl=np.exp(flat(nominal)),
      key=.5+.5*flat(np.sign(p0-.5)*sign),expected_acc=.5+flat((p0-.5)*sign),
      product=flat(res*u),shortcut=flat(res*c),bias=flat(res),mse=flat(res**2),rare=flat(nominal[...,rare]),
      flipA=flat(lA),flipN=flat(lN),fliptruth=flat(loss(za,1-p0)),flipresponse=flat((z*za)<0),
      gram2=m2,rbf=kg,rank2=rank,rankrbf=rg,zero=flat(np.exp(-2*obs**2)),pair=flat(np.exp(-2*pair**2)),
      temp=coef[idx,...,0],intercept=coef[idx,...,1])
   for i,w in enumerate(worlds):
    for a,name in enumerate(allnames):
     d={m:float(v[i,:,a].mean()) for m,v in vals.items()}
     if w=='null':d['key']=''
     out.append(dict(block=j,shift=condition,step=k,world=w,arm=name,rare_n=int(rare.sum()),**d))
   assert np.allclose(vals['nll'][:,:,10:],vals['nll'][:,:1,10:])
   assert np.max(abs(vals['nll'][:,:,10]-vals['flipN'][:,:,10]))<1e-12
   if k==0: assert np.ptp(vals['nll'][:,:,:10],axis=2).max()<1.e-12
 save(f'held/{j}.npz',**sources)
 write(f'held/{j}.csv',out)
 return rr.min(),rr.max()
if __name__=='__main__':
 for f in ['LOCK.sha','TRAIN.sha','CAL.sha','TRAINED.sha','FROZEN.sha','EVAL.sha']:verify(f)
 start=time.monotonic()
 for j in blocks:
  rr=evaluate(j)
  print(j,*rr,round(time.monotonic()-start,2),flush=True)
 seal('SCORED.sha',['EVAL.sha','FROZEN.sha']+[f'held/{j}.{s}' for j in blocks for s in ('csv','npz')])
