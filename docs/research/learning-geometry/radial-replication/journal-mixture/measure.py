import torch as t
from calibration import forward, fit
@t.no_grad()
def observe(m,probe,dev,panels,prev,rare):
 diag=fit(m,probe,dev)
 beta=float(diag[0])
 res=[];history=[];geom=[]
 track=hasattr(m.body[0],"capture")
 if track:
  for block in m.body[:2]: block.capture=True
 ids=t.arange(2046,device='cuda')
 for i,(w,a) in enumerate(panels):
  out=[];hist=[]
  for k,(x,b) in enumerate(zip(w.split(32),a.split(32))):
   z=forward(m,probe,x,b)[1].double()
   if track:geom.append(t.stack([block.summary for block in m.body[:2]]))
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
   truth=q.gather(-1,y[...,None])
   leading=(q>truth)|((q==truth)&(ids<=y[...,None]))
   assert t.equal(leading.sum(-1),r)
   head=q.masked_fill(~leading,-t.inf).logsumexp(-1)
   comp=head-truth.squeeze(-1)-lr
   tail=q.logsumexp(-1)-head
   assert (comp>=-1e-10).all() and (tail>=-1e-10).all() and (cal-lr-comp-tail).abs().max()<1e-10
   now=t.stack((best,r))
   delta=now!=(prev[i][k] if prev else now)
   hist.append(now)
   out.append(t.stack([raw,cal,(r==1).double(),lr,1/r.double(),delta[0].double(),delta[1].double(),cal-lr,raw-cal,rare[y].double(),cal*rare[y],lr*rare[y],cal*(~rare[y]),lr*(~rare[y]),comp,tail]).mean(2).T)
  assert len(hist)==(len(w)+31)//32
  history.append(hist);res.append(t.cat(out))
 if track:
  for block in m.body[:2]:block.capture=False
  m.geometry=(t.stack(geom).sum(0)/sum(a.numel() for _,a in panels)).cpu().numpy()
 return diag,t.cat(res).cpu().numpy(),history
