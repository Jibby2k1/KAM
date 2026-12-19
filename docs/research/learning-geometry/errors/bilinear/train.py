from common import *
import torch as t
t.set_num_threads(2);t.set_num_interop_threads(1);t.set_default_dtype(t.float64)
def arrays(j):
 X,y,_,J,_=panel(j,0)
 L=np.column_stack([X,np.ones(len(X))])
 P=features(X)*np.sqrt(32.)
 sham=X.copy();sham[:,[0,2]]*=J[:,None]
 def wh(Z):
  Z=Z-L@np.linalg.lstsq(L,Z,rcond=None)[0]
  E,V=np.linalg.eigh(Z.T@Z/len(X))
  assert E.min()>1e-8
  Q=Z@((V/np.sqrt(E))@V.T)
  assert abs(L.T@Q/len(X)).max()<1e-12 and abs(Q.T@Q/len(X)-np.eye(28)).max()<1e-11
  return np.column_stack([np.zeros(len(X)),Q])
 W=wh(P[:,1:])
 B=wh(features(sham)[:,1:]*np.sqrt(32.))
 return map(t.as_tensor,[L,y,np.stack([P,W,B,W])])
def train(j):
 L,y,F=arrays(j)
 original=init(j)
 w=t.tensor(original,requires_grad=True)
 opt=t.optim.Adam([w],lr=.03,foreach=False)
 saved=[original];trace=[]
 for k in range(1,97):
  opt.zero_grad(set_to_none=True)
  z=L@w[...,:72].reshape(4,3,5,9,8)
  logit=(z*(w[...,None,72:80]+w[...,None,80:].tanh()*z.roll(-1,-1))).sum(-1)/np.sqrt(8.)
  ce=t.nn.functional.binary_cross_entropy_with_logits(logit,y[:,None,None,:].expand_as(logit),reduction='none').mean(-1)
  r=(y[:,None,None,:]-logit.sigmoid())[:,:,1:].reshape(12,4,48,16).permute(1,2,0,3)
  mean=r@F.reshape(4,48,16,29)/16
  sq=mean.sum(1).square().sum(-1)
  U=(sq-mean.square().sum((1,3)))/(48*47)
  extra=t.cat([U[:3],sq[3:]/48**2]).T.reshape(4,3,4)
  loss=ce+t.cat([t.zeros_like(ce[:,:,:1]),extra],2)
  trace.append(loss.detach().numpy())
  loss.sum().backward()
  if k==1:grad=w.grad.detach().numpy().copy()
  opt.step()
  if k in steps:saved.append(w.detach().numpy().copy())
 assert all(np.isfinite(a).all() for a in (saved,trace,grad))
 save(f'fits/{j}.npz',theta=np.stack(saved),grad=grad,trace=np.stack(trace))
 print(j,flush=True)
if __name__=='__main__':
 verify('LOCK.sha')
 for j in blocks:train(j)
 seal('TRAINED.sha',['LOCK.sha']+[f'fits/{j}.npz' for j in blocks])
