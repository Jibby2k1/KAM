"""Streaming two-expert correction of a binary vocabulary partition."""
import torch as t
def protect(logits,visible,capital):
 """visible[:,i] is the token already visible before logits[:,i] predict i+1.

 Returns normalized log probabilities. Call on a whole prefix, one article per
 row. At the final position no next-token label is used or required.
 """
 if logits.shape[:2]!=visible.shape or logits.shape[2]!=capital.numel():raise ValueError('shape')
 lp=logits.double().log_softmax(-1)
 g=capital[visible].long()
 n=t.arange(1,g.shape[1]+1,device=g.device,dtype=t.float64)
 r=(g.cumsum(1).double()+.5)/(n+1)
 prior=t.stack([t.log1p(-r),r.log()],-1)
 neural=t.stack([t.logsumexp(lp[...,m],-1) for m in [~capital,capital]],-1)
 # Expert log likelihoods through position i are known before predicting i+1.
 logp=t.stack([neural,prior],2)
 obs=logp[:,:-1].gather(-1,g[:,1:,None,None].expand(-1,-1,2,1)).squeeze(-1)
 history=t.nn.functional.pad(obs.cumsum(1),(0,0,1,0))
 logw=history.log_softmax(-1)
 logmix=(logp+logw[...,None]).logsumexp(2)
 return lp+(logmix-neural)[:,:,capital.long()]
