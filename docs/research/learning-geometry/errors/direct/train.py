from common import *
import torch as t
import time
t.set_num_threads(2);t.set_num_interop_threads(1);t.set_default_dtype(t.float64)
def setup(j):
 x,y,p,J,T=panel(j,0)
 sham=x.copy();sham[:,[0,2]]*=J[:,None]
 assert np.all(sham.reshape(-1,2,8).sum(1)==x.reshape(-1,2,8).sum(1))
 return [t.as_tensor(v) for v in (np.column_stack([x,np.ones(len(x))]),y,features(x),x/np.sqrt(8),features(sham))]
def pred(w,x):
 z=x@w[...,:72].reshape(4,3,10,9,8)
 extra=t.cat([z[:,:,0:1],z[:,:,1:2].abs(),z[:,:,2:3]*z[:,:,2:3].roll(-1,-1),z[:,:,3:].abs()],dim=2)
 return (z*w[...,None,72:80]+extra*w[...,None,80:].tanh()).sum(-1)/(8**.5)
def gram(e,f):
 m=e.reshape(4,3,48,1,16)@f.reshape(48,16,-1)/16
 return (m.sum(2).square().sum((-1,-2))-m.square().sum((-1,-2,-3)))/(48*47)
def objective(w,batch):
 x,y,f,g,sh=batch
 z=pred(w,x);e=y[:,None,None]-z.sigmoid()
 log=t.nn.functional.binary_cross_entropy_with_logits(z,y[:,None,None].expand_as(z),reduction='none').mean(-1)
 zero=t.zeros_like(log[:,:,:4]);pair=e[:,:,8]-e[:,:,8].roll(16,-1)
 terms=[32*gram(e[:,:,4],f),8*gram(e[:,:,5],g),32*gram(e[:,:,6],sh),
        (1-(-2*e[:,:,7].square()).exp()).mean(-1),(1-(-2*pair.square()).exp()).mean(-1)]
 return log+t.cat([zero,t.stack(terms,2),zero[:,:,:1]],2),z
def run(j):
 b=setup(j);initial=init(j);w=t.tensor(initial,requires_grad=True)
 opt=t.optim.Adam([w],lr=.03,foreach=False)
 saved=[initial];orig=pred(w,b[0]).detach()
 assert t.equal(orig,orig[:,:,0:1].expand_as(orig))
 trace=[]
 for step in range(1,97):
  opt.zero_grad(set_to_none=True);loss,z=objective(w,b);loss.sum().backward()
  w.grad[:,:,3,:72]=0
  if step==1:
   first=w.grad.detach().numpy().copy();loss1=loss.detach().numpy().copy()
  prev=w.detach()[:,:,9].clone()
  opt.step()
  with t.no_grad():
   if step==1:
    rms=(pred(w,b[0])-orig).square().mean(-1).sqrt()
    ratio=rms[:,:,4]/rms[:,:,1]
    assert t.isfinite(ratio).all() and t.all(ratio>0)
   w[:,:,9].copy_(prev+ratio[...,None]*(w[:,:,9]-prev))
   if step==1:actual=(pred(w,b[0])-orig).square().mean(-1).sqrt()[:,:,9]/rms[:,:,4]
   trace.append(loss.detach().numpy().copy())
   if step in steps:saved.append(w.detach().numpy().copy())
 theta=np.stack(saved)
 for k in [theta,first,trace]:assert np.all(np.isfinite(k))
 assert np.all(theta[:,:,:,3,:72]==initial[:,:,3,:72])
 check=np.max(abs(score(theta[-1],b[0].numpy()[:,:8])-pred(w,b[0]).detach().numpy()))
 assert check<1.e-11
 save(f'fits/{j}.npz',theta=theta,ratio=ratio.numpy(),actual=actual.numpy(),grad=first,loss1=loss1,trace=np.stack(trace))
 print(j,'first change ratio to SM',actual.min().item(),actual.max().item(),'drift',check,'elapsed',round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
 start=time.monotonic()
 for f in ['LOCK.sha','TRAIN.sha']:verify(f)
 for j in blocks:run(j)
 seal('TRAINED.sha',['TRAIN.sha']+[f'fits/{j}.npz' for j in blocks])
