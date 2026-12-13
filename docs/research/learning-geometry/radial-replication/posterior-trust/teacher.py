from prior import *
def marginal(w,labels):
 def freq(i):
  n=np.bincount(w[labels!=i,1:].ravel(),minlength=V)+.5
  return n/n.sum()
 return np.stack([freq(i) for i in range(4)]).astype(np.float32)
def distribution(bank,x,fold,perm,arm):
 f=fold.long()[:,None]
 if arm=='G':q=bank.freq[f].expand(*x.shape,V)
 elif arm=='U':q=torch.full((*x.shape,V),1./V,device=x.device)
 elif arm in ('C','P'):q=bank.data['base'][f,x if arm=='C' else perm]
 else:raise ValueError(arm)
 return q/q.sum(-1,keepdim=True)
def correction(logits,target,q):
 return (logits.gather(-1,target[...,None]).squeeze(-1)-(q*logits).sum(-1)).mean()
