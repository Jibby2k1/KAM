from prior import *
def distribution(bank,x,fold,prev,arm):
 if arm=='C':
  q=bank.data['base'][fold.long()[:,None],x]
 else:
  previous=prev if arm=='S' else torch.where(prev<0,-1,x.roll(1,1))
  q=bank.lookup(x,fold,previous)
 return q/q.sum(-1,keepdim=True)
def correction(logits,target,q):
 # Teacher CE minus hard CE, with a shared normalizer.
 return (logits.gather(-1,target[...,None]).squeeze(-1)-(q*logits).sum(-1)).mean()
