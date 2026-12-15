import torch as t
@t.no_grad()
def project_row(x,y):
 x,y=x.double(),y.double()
 target=y.log_softmax(-1)
 p=target.exp()
 goal=(p*x).sum(-1,keepdim=True)
 b=t.ones_like(goal)
 def terms(b):
  lt=(x*b).log_softmax(-1)
  q=lt.exp()
  mu=(q*x).sum(-1,keepdim=True)
  var=(q*(x-mu).square()).sum(-1,keepdim=True)
  return lt,q,mu-goal,var
 lo=t.full_like(b,.125);hi=t.full_like(b,8.)
 for _ in range(48):
  lt,q,diff,var=terms(b)
  fixed=diff.abs()<1e-11
  if bool(fixed.all()):break
  lo=t.where(diff<0,b,lo)
  hi=t.where(diff>0,b,hi)
  step=b-diff/var
  b=t.where(fixed,b,t.where((step>lo)&(step<hi),step,(lo+hi)/2))
 else:raise ArithmeticError('No interior moment solution')
 r=x.log_softmax(-1)
 full=(p*(target-r)).sum(-1)
 residual=(p*(target-lt)).sum(-1)
 part=(q*(lt-r)).sum(-1)
 assert (full-part-residual).abs().max()<1e-10
 return b,t.stack([full,part,residual],-1)
@t.no_grad()
def gain(x,y,labels):
 x,y=x.double(),y.double()
 r=x.log_softmax(-1);p=y.log_softmax(-1)
 d=y-x
 alignment=d.gather(-1,labels[...,None]).squeeze(-1)-(r.exp()*d).sum(-1)
 penalty=(r.exp()*(r-p)).sum(-1)
 benefit=(p-r).gather(-1,labels[...,None]).squeeze(-1)
 assert (alignment-penalty-benefit).abs().max()<1e-11
 return t.stack([alignment,penalty,benefit],-1)
