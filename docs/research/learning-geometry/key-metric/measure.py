import torch as t,math
def measure(q,k,r,u,v):
 z=q+(r+u+v).flatten(-2)
 l=q.shape[-2]
 mask=t.ones(l,l,dtype=t.bool).triu(1)
 s=((z@k.transpose(-1,-2))/math.sqrt(32)).masked_fill(mask,-t.inf)
 p=s.softmax(-1)
 def avg(x):return (x*p).sum(-1,keepdim=True)
 def mean(x):return x.mean((0,2,3)).numpy()
 rows=[]
 for e in [r+u+v,r,u,v]:
  a=e.flatten(-2)
  d=-(a@k.transpose(-1,-2))/math.sqrt(32)
  centered=d-avg(d)
  fisher=avg(centered**2)
  kl=avg(t.expm1(centered)-centered).log1p()
  direct=avg((s.log_softmax(-1)-(s+d).log_softmax(-1)).masked_fill(mask,0))
  assert kl.min()>=0 and (kl-direct).abs().max()<8e-15
  assert kl[:,:,0].max()==0
  if not rows:
   other=d+1
   assert ((other-avg(other))-centered).abs().max()<2e-15
  rows.append([mean((a*a).sum(-1,keepdim=True)),mean(fisher),mean(kl)])
 return rows
