import torch as t
from calibration import forward, fit
@t.no_grad()
def observe(m,probe,dev,panels,prev,rare,paired):
 diag=fit(m,probe,dev)
 beta=float(diag[0])
 res=[];history=[]
 ids=t.arange(2046,device='cuda')
 for i,(w,a) in enumerate(panels):
  out=[];hist=[]
  for k,(x,b) in enumerate(zip(w.split(32),a.split(32))):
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
   truth=q.gather(-1,y[...,None])
   leading=(q>truth)|((q==truth)&(ids<=y[...,None]))
   assert t.equal(leading.sum(-1),r)
   head=q.masked_fill(~leading,-t.inf).logsumexp(-1)
   comp=head-truth.squeeze(-1)-lr
   tail=q.logsumexp(-1)-head
   assert (comp>=-1e-10).all() and (tail>=-1e-10).all() and (cal-lr-comp-tail).abs().max()<1e-10
   extra=[]
   if paired is not None:
    dot,pr,bd=paired
    d=forward(dot,pr,x,b)[1].double()*bd
    td=d.gather(-1,y[...,None])
    mask=(d>td)|((d==td)&(ids<=y[...,None]))
    def within(u,U):return u.masked_fill(~U,-t.inf).logsumexp(-1)-u.gather(-1,y[...,None]).squeeze(-1)
    da,db,ra,rb=within(d,mask),within(d,leading),within(q,mask),within(q,leading)
    total=nll(d)-cal
    fixed=((da-ra)+(db-rb))/2
    move=((da-db)+(ra-rb))/2
    assert (fixed+move-da+rb).abs().max()<1e-10
    overlap=(mask&leading).sum(-1)/(mask|leading).sum(-1).double()
    extra=[fixed,total-fixed,move,da-ra,db-rb,overlap]
   now=t.stack((best,r))
   delta=now!=(prev[i][k] if prev else now)
   hist.append(now)
   out.append(t.stack([raw,cal,(r==1).double(),lr,1/r.double(),delta[0].double(),delta[1].double(),cal-lr,raw-cal,rare[y].double(),cal*rare[y],lr*rare[y],cal*(~rare[y]),lr*(~rare[y]),comp,tail,*extra]).mean(2).T)
  assert len(hist)==(len(w)+31)//32
  history.append(hist);res.append(t.cat(out))
 return diag,t.cat(res).cpu().numpy(),history
