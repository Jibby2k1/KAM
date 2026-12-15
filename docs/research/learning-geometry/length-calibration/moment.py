"""Descriptive and train-fitted temperature projection for one block of rows."""
import torch as t
@t.no_grad()
def measure(x,y):
 x=x.double()
 p=y.double().log_softmax(-1)
 r=x.log_softmax(-1)
 prob=p.exp()
 target=(prob*x).sum(-1)
 def stats(beta):
  l=(x*beta).log_softmax(-1)
  q=l.exp()
  m=(q*x).sum(-1)
  var=(q*(x-m[...,None]).square()).sum(-1)
  return l,q,m,var
 b=t.ones((),dtype=t.double,device=x.device)
 for _ in range(12):
  l,q,m,v=stats(b)
  step=(m-target).mean()/v.mean()
  b=(b-step).clamp(.125,8)
 l,q,m,v=stats(b)
 def kl(a,log_a,log_b):return (a*(log_a-log_b)).sum(-1)
 all_kl=kl(prob,p,r)
 rem=kl(prob,p,l)
 shared=kl(q,l,r)
 diff=target-m
 err=all_kl-rem-shared-(b-1)*diff
 assert err.abs().max()<1e-11 and diff.mean().abs()<1e-10
 return b,t.stack([all_kl,rem,shared,diff],-1)
