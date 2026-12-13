import numpy as np,torch as t
from base import first
from transfer import masks
CHECKS=(0,32,128,512,1024,1536,2048)
def states(m,w,flags):
 x=w[:,:-1]
 a=masks(x,flags)
 h=m.body[2](m.body[1](first(m,x,a,None)+a[...,None]*m.flag))
 return t.cat([h[:,15::19].double(),t.ones_like(h[:,15::19,:1]).double()],2),w[:,16::19]
def gradient(h,y,p):
 err=-p.clone()
 err.scatter_add_(1,y[:,None],t.ones_like(p[:,:1]))
 return err.T@h/len(y)
def unit(x):return x/x.norm(dim=(-1,-2),keepdim=True)
def probe(x,y,z,rare,dirs):
 p=z.softmax(1)
 base=z.logsumexp(1)
 ry=rare[y]
 l1=z[:,rare].logsumexp(1)
 l0=z[:,~rare].logsumexp(1)
 cond=t.where(ry[:,None],rare[None,:],~rare[None,:])
 pc=t.exp(z-t.where(ry,l1,l0)[:,None]).masked_fill(~cond,0)
 assert (pc.sum(1)-1).abs().max()<1e-9
 true=z.gather(1,y[:,None]).flatten()
 out=[]
 for u in dirs.split(4):
  v=x@u.transpose(1,2)
  actual=v.gather(2,y[None,:,None].expand(len(v),-1,1)).squeeze(-1)
  expect=(p*v).sum(-1)
  inside=(pc*v).sum(-1)
  plus=actual-((z+v).logsumexp(2)-base)
  minus=-actual-((z-v).logsumexp(2)-base)
  out.append(t.stack([plus,minus,actual-expect,inside-expect,actual-inside],-1))
 out=t.cat(out)
 assert (out[:,:,2]-out[:,:,0]).min()>-1e-10 and (-out[:,:,2]-out[:,:,1]).min()>-1e-10
 return out,t.stack([base-true,base-t.where(ry,l1,l0),ry.double()],1)
@t.no_grad()
def run(m,opt,panels,j,bag):
 device=m.flag.device
 with np.load('views.npz') as views:flags=t.tensor(views['table'],device=device)
 rare=t.tensor(np.load('freq.npy')<10,device=device)
 params=[m.vocab.weight,m.vocab.bias]
 W=t.cat([params[0],params[1][:,None]],1).double()
 if j:
  assert all(opt.state[k]['step'].item()==j for k in params)
  a,b=[opt.state[k]['exp_avg_sq'] for k in params]
  pre=1/((t.cat([a,b[:,None]],1).double()/(1-.95**j)).sqrt()+1e-8)
 else:pre=t.ones_like(W)
 singles=[];shams=[];small=[]
 for w,_ in panels:
  h,y=states(m,w[:128],flags)
  assert h.shape==(128,8,193)
  h=h.flatten(0,1);p=(h@W.T).softmax(1)
  singles.append(gradient(h,y.flatten(),p))
  shams.append(gradient(h,y.roll(1,0).flatten(),p))
  small.append(gradient(h[:256],y[:32].flatten(),p[:256]))
 single,sham,parts=map(t.stack,(singles,shams,small))
 rows=[];baselines=[];norms=[]
 for i,(w,_) in enumerate(panels):
  h,y=states(m,w[-256:],flags);h=h.flatten(0,1);y=y.flatten()
  z=h@W.T
  group=parts[[k for k in range(5) if k!=i]]
  dirs=[]
  for weight in [1.,pre]:
   sub=group*weight
   dirs.append(t.cat([unit(single*weight),unit(sham*weight),unit(sub.mean(0,keepdim=True)),unit(unit(sub).mean(0,keepdim=True))]))
  dirs=t.cat(dirs)*.01
  norms.append(dirs.norm(dim=(1,2)))
  result,base=probe(h,y,z,rare,dirs)
  rows.append(result.reshape(2,12,8,256,5).mean(3))
  baselines.append(base.reshape(8,256,3).mean(1))
 bag[f'map{j}']=t.stack(rows).cpu().numpy()
 bag[f'base{j}']=t.stack(baselines).cpu().numpy()
 bag[f'norm{j}']=t.stack(norms).cpu().numpy()
