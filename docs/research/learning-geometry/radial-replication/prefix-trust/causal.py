import numpy as np,torch as t
from context import setup,states,shift
def features(m,w,info,beta,heads):
 data=states(m,w,info,beta)
 g,r,h,p,cond,width=data[:6]
 a,u=[shift(data,k,head).clamp(-15,15)+b for k,(head,b) in heads.items()]
 raw=(u-a).reshape(-1,150)
 c=t.zeros_like(raw)
 c[:,1:]=raw[:,1:]-raw[:,:-1].cumsum(1)/t.arange(1,150,device=w.device)
 odds=(g+a).reshape(-1,150)
 y=r.reshape(-1,150).double()
 def loss(z):return t.nn.functional.softplus(z,threshold=100)-y*z
 la=loss(odds)
 gain=la-loss(odds+c)
 count=info[2][w[:,:32]].sum(1)
 hidden=h.reshape(-1,150,192)[:,:32].double().mean(1)
 x=t.cat([count[:,None],gain[:,:31].sum(1,keepdim=True),hidden],1)
 cond=cond.reshape(-1,150)
 width=width.reshape(-1,150)
 stats=t.stack([(la+cond).sum(1),gain.sum(1),width[:,31:].sum(1),cond[:,31:].sum(1),la[:,31:].sum(1),y[:,31:].sum(1)],1)
 return t.cat([x,stats,gain[:,31:],y[:,31:]],1)
@t.no_grad()
def run_causal(m,panels,dev,bag,name,held=False):
 device=dev[0].device;beta=float(bag['scale2048']);info=setup(device)
 with np.load('../xpiececontext-v1b/'+name) as ref:
  heads={}
  for key in ['biases','weightsA','weightsH']:bag[key]=ref[key]
  for k,i in [('A',2),('H',4)]:
   v=t.tensor(bag['weights'+k],device=device)
   l=(len(v)-1)//3
   heads[k]=((v[:l],v[l:2*l],v[2*l:]),float(bag['biases'][i]))
 for i,(w,_) in enumerate(panels):
  r=t.cat([features(m,b,info,beta,heads) for b in w.split(64)])
  alt=w[:64].clone()
  alt[:,32:]=(alt[:,32:]+1)%2046
  assert t.equal(features(m,alt,info,beta,heads)[:,:194],r[:64,:194])
  r=r.cpu().numpy()
  assert r.shape==(len(w),438) and np.isfinite(r).all()
  if not held:
   with np.load('../xpieceposterior-v1/'+name) as old:
    prev=old[f'seq{i}']
    np.testing.assert_allclose(r[:,194],prev[:,4],atol=1e-7,rtol=0)
    np.testing.assert_allclose(r[:,195],prev[:,4]-prev[:,5],atol=1e-7,rtol=0)
  bag[f'prefix{i}']=r
