import torch as t
from calibration import forward, fit
@t.no_grad()
def observe(m,probe,dev,panels,prev):
 diag=fit(m,probe,dev)
 beta=float(diag[0])
 res=[];history=[]
 ids=t.arange(2046,device='cuda')
 for i,(w,a) in enumerate(panels):
  out=[];hist=[]
  for k,(x,b) in enumerate(zip(w[:256].split(32),a[:256].split(32))):
   z=forward(m,probe,x,b)[1].double()
   y=x[:,1:]
   def rank(q):
    truth=q.gather(-1,y[...,None])
    return 1+((q>truth)|((q==truth)&(ids<y[...,None]))).sum(-1)
   r=rank(z);q=z*beta
   assert t.equal(r,rank(q))
   best=z.argmax(-1)
   assert t.equal(best==y,r==1)
   def nll(u):return u.logsumexp(-1)-u.gather(-1,y[...,None]).squeeze(-1)
   raw=nll(z);cal=nll(q);lr=r.double().log()
   assert (cal+1e-10>=lr).all()
   now=t.stack((best,r))
   delta=now!=(prev[i][k] if prev else now)
   hist.append(now)
   out.append(t.stack([raw,cal,(r==1).double(),lr,1/r.double(),delta[0].double(),delta[1].double(),cal-lr,raw-cal]).mean((1,2)))
  assert len(hist)==8 and len(w)>=256
  history.append(hist);res.append(t.stack(out))
 return diag,t.stack(res).cpu().numpy(),history
