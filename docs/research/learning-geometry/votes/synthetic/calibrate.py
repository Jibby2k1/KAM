from common import *
def select(logits,y):
 labels=y[None,:,None,:]
 best=np.full(logits.shape[:-1],np.inf)
 coeff=np.zeros((*best.shape,2))
 for scale in np.arange(13)*.25:
  lo=np.full_like(best,-2.);hi=-lo
  x=scale*logits
  for _ in range(24):
   m=(lo+hi)/2
   below=sig(x+m[...,None]).mean(-1)<labels.mean(-1)
   lo=np.where(below,m,lo)
   hi=np.where(below,hi,m)
  a=(lo+hi)/2
  z=x+a[...,None]
  loss=(np.logaddexp(0.,z)-labels*z).mean(-1)
  take=loss<best
  coeff[take,0]=scale;coeff[take,1]=a[take];best[take]=loss[take]
 assert np.isfinite(best).all()
 return dict(coeff=coeff,loss=best)
def calibrate(b,fit):
 L,P,y,p,u=panel(b,2)
 g=joint(fit['theta'],L,P,u,fit['axis'],fit['ref'])
 assert g.shape==(5,4,16,512)
 return select(g,y)
if __name__=='__main__':
 verify('LOCK.sha');verify('TRAINED.sha')
 for b in blocks:
  with np.load(f'fits/{b}.npz') as d:obj=calibrate(b,d)
  save(f'cal/{b}.npz',**obj)
  print(b,flush=True)
 seal('FROZEN.sha',['LOCK.sha','TRAINED.sha']+[f'cal/{b}.npz' for b in blocks])
