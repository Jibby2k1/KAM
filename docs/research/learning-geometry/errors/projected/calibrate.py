from common import *
import time
def calib(logits,labels):
 y=np.broadcast_to(labels[None,:,None,None,:],logits.shape)
 shape=logits.shape[:-1]
 mean_y=y.mean(-1)
 best=np.full(shape,np.inf)
 coeff=np.zeros((*shape,2))
 for scale in np.arange(13)*.25:
  x=logits*scale
  lo=np.full(shape,-2.);hi=-lo
  for _ in range(24):
   v=(lo+hi)/2
   below=prob(x+v[...,None]).mean(-1)<mean_y
   lo=np.where(below,v,lo);hi=np.where(below,hi,v)
  b=(lo+hi)/2
  z=x+b[...,None]
  ce=(np.logaddexp(0,z)-y*z).mean(-1)
  ok=ce<best
  coeff[ok,0]=scale
  coeff[ok,1]=b[ok];best[ok]=ce[ok]
 assert np.all(np.isfinite(best))
 return coeff,best
if __name__=='__main__':
 start=time.monotonic()
 for f in ['LOCK.sha','TRAINED.sha','CAL.sha']:verify(f)
 for j in blocks:
  fit=panel(j,0)
  x,y,p,J,T=panel(j,1)
  with np.load(f'fits/{j}.npz') as d:z=forecast(d['theta'],fit,x)
  assert z.shape==(5,4,3,13,512)
  coeff,ce=calib(z,y)
  save(f'cal/{j}.npz',coeff=coeff,ce=ce)
  print(j,round(time.monotonic()-start,2),flush=True)
 seal('FROZEN.sha',['CAL.sha','TRAINED.sha']+[f'cal/{j}.npz' for j in blocks])
