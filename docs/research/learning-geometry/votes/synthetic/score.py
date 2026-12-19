from common import *
shifts=['reversed','familiar']
metrics='nll rare ordinary sampled brier accuracy raw c d cosine capture remove negate swap dropD dropDrare dropC'.split()
def measure(b,r,fit,cal):
 L,P,y,p,u=panel(b,3,r)
 theta,ref,axis=fit['theta'],fit['ref'],fit['axis']
 coef=cal['coeff']
 scale,bias=coef[...,0,None],coef[...,1,None]
 a,k=rule(b)
 base,q,h=branches(theta,L)
 raw=joint(theta,L,P,u,axis,ref)
 assert raw.shape==(5,4,16,2048)
 net=raw*scale+bias
 truth=p[None,:,None]
 rare=L[:,14]!=0
 assert rare.sum()==256
 def meanloss(logits):
  return (np.logaddexp(0,logits)-truth*logits).mean(-1)
 loss=np.logaddexp(0,net)-truth*net
 nll=loss.mean(-1)
 sampled=(np.logaddexp(0,net)-y[None,:,None]*net).mean(-1)
 prob=sig(net)
 brier=((prob-truth)**2+truth*(1-truth)).mean(-1)
 valid=truth!=.5
 ok=np.where(net==0,.5,((net>0)==(truth>.5)).astype(float))
 accuracy=np.where(valid,ok,0.).sum(-1)/np.maximum(1,valid.sum(-1))
 accuracy[:,3]=np.nan
 lin=np.concatenate((theta[...,:15],np.broadcast_to(ref[None,:,:,:15],(5,4,5,15))),axis=2)
 def interactions(x):
  z=L[:,7:13]
  train=(theta[...,15:21]@x.T)*(theta[...,21:]@z.T)
  Q=(x[:,:,None]*z[:,None,:]).reshape(len(L),-1)
  fixed=np.zeros((4,5,len(L)))
  fixed[:,1]=ref[:,1,15:]@Q.T
  fixed[:,2]=ref[:,2,15,None]*(axis[:,0]@x.T)*(axis[:,1]@z.T)
  fixed[:,3]=ref[:,3,15,None]*Q[:,0]
  fixed[:,4]=ref[:,4,15,None]*(x@a)*(z@k)
  return np.concatenate((train,np.broadcast_to(fixed,(5,*fixed.shape))),2)
 x=L[:,1:7]
 prod=interactions(x)
 removed=raw-prod
 assert np.max(abs(removed-lin@L.T))<1e-11
 assert np.max(abs(removed+prod-raw))<1e-11
 assert np.max(abs(base+(10*q)*(.1*h)-raw[:,:,:11]))<1e-11
 edited=lambda u:(u*scale+bias)
 swap=interactions(np.roll(x,16,axis=0))
 direct=edited(raw-lin[...,14,None]*L[:,14])
 shortcut=edited(raw-lin[...,13,None]*L[:,13])
 Q=theta[...,15:21];K=theta[...,21:]
 V=Q[...,None]*K[...,None,:]
 T=np.outer(a,k)
 # Only a rank-one branch has a single learned feature direction.
 cosine=np.full_like(nll,np.nan)
 cosine[:,:,:11]=(V*T).sum((-1,-2))/np.linalg.norm(V,axis=(-1,-2))
 out=np.stack([nll,loss[...,rare].mean(-1),loss[...,~rare].mean(-1),sampled,brier,accuracy,meanloss(raw),lin[...,13],lin[...,14],cosine,cosine**2,meanloss(edited(removed)),meanloss(edited(removed-prod)),meanloss(edited(removed+swap)),meanloss(direct),(np.logaddexp(0.,direct)-truth*direct)[...,rare].mean(-1),meanloss(shortcut)],axis=-1)
 assert out.shape==(5,4,16,len(metrics))
 assert np.isfinite(np.delete(out,[5,9,10],axis=-1)).all()
 assert abs(nll-.125*out[...,1]-.875*out[...,2]).max()<1e-12
 assert abs(out[:,:,:11,9]).max()<=1+1e-12
 return out
def score(b,fit,cal):
 panels=[measure(b,r,fit,cal) for r in [.125,.875]]
 return np.stack(panels)
if __name__=='__main__':
 verify('LOCK.sha');verify('TRAINED.sha');verify('FROZEN.sha')
 for b in blocks:
  with np.load(f'fits/{b}.npz') as d,np.load(f'cal/{b}.npz') as c:res=score(b,d,c)
  save(f'held/{b}.npz',metrics=res)
  print(b,flush=True)
 seal('SCORED.sha',['LOCK.sha','FROZEN.sha']+[f'held/{b}.npz' for b in blocks])
