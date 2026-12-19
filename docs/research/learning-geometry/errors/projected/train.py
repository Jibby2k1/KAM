from common import *
import torch as t
import time
t.set_num_threads(2);t.set_num_interop_threads(1);t.set_default_dtype(t.float64)
modes=[1,3,4,5,6,7,8]
def setup(j):
 x,y,p,J,T=panel(j,0)
 L=np.column_stack([x,np.ones(len(x))])
 Q=np.ones((len(x),1))
 R=L[np.random.default_rng(752000+j).permutation(len(x))]
 sham=x.copy();sham[:,[0,2]]*=J[:,None]
 P=features(x)[:,1:]*np.sqrt(32)
 PS=features(sham)[:,1:]*np.sqrt(32)
 def project(q,p):
  assert np.linalg.matrix_rank(q)==q.shape[1]
  d=p-q@np.linalg.lstsq(q,p,rcond=None)[0]
  assert np.max(abs(q.T@d/len(d)))<1e-12
  return d
 def whiten(d):
  e,V=np.linalg.eigh(d.T@d/len(d))
  assert min(e)>1.e-8
  z=d@((V*e**(-.5))@V.T)
  assert np.max(abs(z.T@z/len(z)-np.eye(28)))<1e-10
  return z
 u=project(L,P);c=project(Q,P)
 ones=np.full((len(x),1),2.)
 f=[np.column_stack([ones,P])]+[np.column_stack([ones*0,v]) for v in
    (whiten(u),whiten(c),whiten(project(R,P)),whiten(project(L,PS)),u,c)]
 stack=np.stack(f)
 return [t.as_tensor(v) for v in (L,y,stack)]
def tangent(j,L,y,F):
 X=L.numpy();P=F.numpy();n=len(X)
 U=X[:,0]*X[:,1]
 e=.3*U
 rows=[]
 for arm,feat in zip(modes,P):
  m=(feat*e[:,None]).reshape(48,16,-1).mean(1)
  full=-(feat@m.mean(0))/(2*n)
  q=np.repeat((m.sum(0)-m)/47,16,axis=0)
  cross=-np.sum(feat*q,axis=1)/(2*n)
  if arms[arm]=='PW':
   assert np.linalg.norm(full@X)<1e-10
   d=U-X@np.linalg.lstsq(X,U,rcond=None)[0]
   assert abs(full@U+.15*(d@d)/n)<1e-10
  rows.append(dict(block=j,arm=arms[arm],linear=np.linalg.norm(full@X),U=full@U,C=full@X[:,2],
     cross_linear=np.linalg.norm(cross@X),cross_U=cross@U,cross_C=cross@X[:,2]))
 return rows
def pred(w,x):
 z=x@w[...,:72].reshape(4,3,10,9,8)
 extra=t.cat([z[:,:,:2].abs(),z[:,:,2:3]*z[:,:,2:3].roll(-1,-1),z[:,:,3:].abs()],dim=2)
 return (z*w[...,None,72:80]+extra*w[...,None,80:].tanh()).sum(-1)/(8**.5)
def objective(w,batch):
 x,y,f=batch
 z=pred(w,x)
 e=y[:,None,None]-z.sigmoid()
 log=t.nn.functional.binary_cross_entropy_with_logits(z,y[:,None,None].expand_as(z),reduction='none').mean(-1)
 # Batch all 12 block/world initializations against each of the seven maps.
 v=e[:,:,modes].reshape(12,7,48,16).permute(1,2,0,3)
 m=(v@f.reshape(7,48,16,29))/16
 total=(m.sum(1).square().sum(-1)-m.square().sum((1,3)))/(48*47)
 aux=t.zeros_like(log)
 aux[:,:,modes]=total.T.reshape(4,3,7)
 return log+aux,z
def run(j):
 b=setup(j);initial=init(j);w=t.tensor(initial,requires_grad=True)
 opt=t.optim.Adam([w],lr=.03,foreach=False)
 saved=[initial];orig=pred(w,b[0]).detach()
 assert t.equal(orig,orig[:,:,0:1].expand_as(orig))
 trace=[]
 for step in range(1,97):
  opt.zero_grad(set_to_none=True);loss,z=objective(w,b);loss.sum().backward()

  if step==1:
   first=w.grad.detach().numpy().copy();loss1=loss.detach().numpy().copy()
  prev=w.detach()[:,:,9].clone()
  opt.step()
  with t.no_grad():
   if step==1:
    rms=(pred(w,b[0])-orig).square().mean(-1).sqrt()
    ratio=rms[:,:,3]/rms[:,:,0]
    assert t.isfinite(ratio).all() and t.all(ratio>0)
   w[:,:,9].copy_(prev+ratio[...,None]*(w[:,:,9]-prev))
   if step==1:actual=(pred(w,b[0])-orig).square().mean(-1).sqrt()[:,:,9]/rms[:,:,3]
   trace.append(loss.detach().numpy().copy())
   if step in steps:saved.append(w.detach().numpy().copy())
 theta=np.stack(saved)
 for k in [theta,first,trace]:assert np.all(np.isfinite(k))

 check=np.max(abs(score(theta[-1],b[0].numpy()[:,:8])-pred(w,b[0]).detach().numpy()))
 assert check<1.e-11
 save(f'fits/{j}.npz',theta=theta,ratio=ratio.numpy(),actual=actual.numpy(),grad=first,loss1=loss1,trace=np.stack(trace))
 checks.extend(tangent(j,*b))
 print(j,'first change ratio to PW',actual.min().item(),actual.max().item(),'drift',check,'elapsed',round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
 start=time.monotonic()
 for f in ['LOCK.sha','TRAIN.sha']:verify(f)
 checks=[]
 for j in blocks:run(j)
 write("tangent.csv",checks)
 seal('TRAINED.sha',['TRAIN.sha','tangent.csv']+[f'fits/{j}.npz' for j in blocks])
