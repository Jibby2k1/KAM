import torch as t,numpy as np
from torch.nn import functional as F
from transfer import masks
from base import first
from partition import fit as intercept
ARMS='BRAPHDX'
def setup(dev):
 with np.load('views.npz') as f:
  flags,width=[t.tensor(f[k],device=dev) for k in ['table','width']]
 return flags,width,t.tensor(np.load('freq.npy')<10,device=dev),t.tensor(np.load('shape.npy'),device=dev)
def states(m,w,info,beta,tail=False):
 flags,width,rare,shape=info
 x=w[:,:-1];a=masks(x,flags)
 h=m.body[1](first(m,x,a,None)+a[...,None]*m.flag)
 h=m.body[2](h[:,-1:] if tail else h)
 y=(w[:,-1:] if tail else w[:,1:]).flatten()
 h=h.reshape(-1,192)
 z=(m.vocab(h)*beta).double()
 r=rare[y]
 rz=z[:,rare].logsumexp(-1);cz=z[:,~rare].logsumexp(-1)
 gap=rz-cz
 cond=t.where(r,rz,cz)-z.gather(1,y[:,None]).flatten()
 p=shape[x]
 if tail:p=t.cat([p[:,-1:],p[:,-8:].mean(1,keepdim=True)],2)
 else:
  s=F.pad(p.long().cumsum(1),(0,0,1,0))
  pos=t.arange(1,151,device=x.device)
  p=t.cat([p,(s[:,1:]-s[:,(pos-8).clamp_min(0)])/pos.clamp_max(8)[None,:,None]],2)
 # Difference between best rare and best common. Resolve ties by token ID.
 rv,ri=z[:,rare].max(1);cv,ci=z[:,~rare].max(1)
 ri=t.where(rare)[0][ri];ci=t.where(~rare)[0][ci]
 return gap,r,h,p.flatten(0,1),cond,width[y],rv-cv,ri==y,ci==y,ri<ci
def collect(m,w,info,beta):
 return tuple(t.cat(k) for k in zip(*(states(m,u,info,beta)[:4] for u in w.split(64))))
def design(data,arm,sham=False):
 gap,r,h,p=data[:4]
 x=gap[:,None]
 if arm=='A':return x
 if arm=='P':return t.cat([x,p],1)
 if arm=='D' and sham:h=h.reshape(2,-1,150,192).roll(1,1).reshape(-1,192)
 if arm=='X':h=t.cat([h[:,:96],h[:,:96]*h[:,96:]],1)
 return t.cat([x,h],1)
def optimize(x,g,r,penalty):
 # Full batch convex optimization in float64. Scale objective for the rare event rate.
 w=t.zeros(x.shape[1]+1,dtype=t.float64,device=x.device,requires_grad=True)
 with t.no_grad():w[0]=float(intercept(g,r)[0])
 opt=t.optim.LBFGS([w],max_iter=160,history_size=25,tolerance_grad=1e-7,tolerance_change=1e-12,line_search_fn='strong_wolfe')
 def closure():
  opt.zero_grad()
  u=g+w[0]+x@w[1:]
  value=1000*(F.binary_cross_entropy_with_logits(u,r.double())+penalty/2*w[1:].square().sum())
  value.backward()
  return value
 with t.enable_grad():
  opt.step(closure);value=closure()
 assert t.isfinite(w).all() and w.grad.abs().max()<.002,(penalty,w.grad.abs().max().item())
 return w.detach(),float(w.grad.abs().max())/1000,float(value.detach())/1000
def shift(data,arm,head):
 if arm in 'BR':return t.zeros_like(data[0])
 mean,std,w=head[:3]
 return ((design(data,arm)-mean)/std)@w[1:]
def auc(x,y):
 # Mann-Whitney statistic with equal scores receiving half credit.
 p=x[y].sort().values
 n=x[~y].sort().values
 return (t.searchsorted(n,p).double()+t.searchsorted(n,p,right=True)).mean()/(2*len(n))
def validation(g,r):
 return [float(u) for x,y in zip(g.chunk(2),r.chunk(2)) for u in (F.binary_cross_entropy_with_logits(x,y.double()),auc(x,y))]
def learn(train,val,dev,store):
 heads={}
 diag=[];valid=[]
 for arm in ARMS:
  head=None
  if arm not in 'BR':
   x=design(train,arm,True)
   mean=x.mean(0);std=x.std(0,correction=0).clamp_min(.05)
   x=(x-mean)/std
   choices=[]
   for l in (.01,.001,.0001):
    w,grad,obj=optimize(x,*train[:2],l)
    h=(mean,std,w)
    v=val[0]+w[0]+shift(val,arm,h).clamp(-15,15)
    loss=float(F.binary_cross_entropy_with_logits(v,val[1].double()))
    choices.append((loss,h))
    diag.append([l,grad,obj,loss,float(w[1:].norm()),float(w[0])])
   head=min(choices,key=lambda q:q[0])[1]
   store['weights'+arm]=t.cat(head).cpu().numpy()
   del x
  valbias=0 if arm=='B' else (float(intercept(*train[:2])[0]) if arm=='R' else head[2][0])
  valid.append(validation(val[0]+valbias+shift(val,arm,head).clamp(-15,15),val[1]))
  offset=shift(dev,arm,head).clamp(-15,15)
  base=dev[0]+offset
  target=dev[1].double().mean()
  lo,hi=-30.,30.
  for _ in range(50):
   mid=(lo+hi)/2
   if (base+mid).sigmoid().mean()<target:lo=mid
   else:hi=mid
  bias=(lo+hi)/2 if arm!='B' else 0.
  assert arm=='B' or abs(float((base+bias).sigmoid().mean()-target))<1e-10
  heads[arm]=(head,bias)
 store['selection']=np.array(diag);store['validation']=np.array(valid)
 store['biases']=np.array([h[1] for h in heads.values()])
 return heads
def summary(data,heads):
 g,r,h,p,cond,width,delta,ri,ci,tie=data
 out=[]
 for arm,(head,b) in heads.items():
  v=shift(data,arm,head)
  z=v.clamp(-15,15)+b
  odds=g+z
  loss=F.binary_cross_entropy_with_logits(odds,r.double(),reduction='none')
  mass=odds.sigmoid()
  prob=delta+z
  right=t.where((prob>0)|((prob==0)&tie),ri,ci)
  out.append(t.stack([t.ones_like(width),width,loss+cond,right,r,r*(loss+cond),loss,cond,mass,(mass-r.double()).square(),v.abs()>15,z],-1))
 return t.stack(out,1)
def panel(m,x,n,info,beta,heads,batch=32):
 windows=x.unfold(0,151,1)
 starts=np.r_[0,n.cumsum()[:-1]]
 prefix=windows[t.as_tensor(starts,device=x.device)]
 out=t.cat([summary(states(m,w,info,beta),heads).reshape(-1,4800,7,12).sum(1) for w in prefix.split(batch)])
 if n.max()>151:
  ix=np.concatenate([np.arange(k+1,k+length-150) for k,length in zip(starts,n)])
  cuts=np.r_[0,(n-151).reshape(-1,32).sum(1).cumsum()]
  tail=t.cat([summary(states(m,windows[i],info,beta,True),heads) for i in t.as_tensor(ix,device=x.device).split(384)])
  assert len(tail)==cuts[-1]
  out+=t.stack([tail[i:j].sum(0) for i,j in zip(cuts,cuts[1:])])
 assert t.isfinite(out).all()
 return out.cpu().numpy()
@t.no_grad()
def run_context(m,panels,dev,bag,name):
 device=dev[0].device;beta=float(bag['scale2048']);info=setup(device)
 put=lambda x:t.tensor(x,device=device,dtype=t.long)
 learnset=[collect(m,u,info,beta) for u in (put(np.load('fit.npy')),put(np.load('valid.npy')),dev[0])]
 heads=learn(*learnset,bag)
 del learnset
 np.testing.assert_allclose(bag['biases'][1],bag['bias2048'][0],atol=1e-7,rtol=0)
 for i,(w,a) in enumerate(panels):
  assert t.equal(masks(w[:,:-1],info[0]),a)
  bag['ctx'+str(i)]=panel(m,w.flatten(),np.full(len(w),151),info,beta,heads,64)
  np.testing.assert_allclose(bag['ctx'+str(i)][:,:2,2],bag[f'freq2048_{i}'][:,1:,0,1],atol=.0001,rtol=0)
 with np.load('views.npz') as d,np.load('../xpieceformat-v1/'+name) as old:
  for i in range(3):
   arr=panel(m,put(d[f'x{i}0']),d[f'n{i}0'],info,beta,heads)
   np.testing.assert_allclose(arr[:,:2,2],old['result'][i,0,1,:,:2,2],atol=.0001,rtol=0)
   bag['ctx'+str(5+i)]=arr
 ext=put(np.load('external.npy'))
 bag['ctx8']=panel(m,ext.flatten(),np.full(len(ext),151),info,beta,heads)
