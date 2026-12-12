import torch as t
def decompose(clean,changed,y):
 z=clean.double()
 v=changed.double()-z
 lp=t.log_softmax(z,-1)
 lq=t.log_softmax(changed.double(),-1)
 p=lp.exp()
 center=(p*v).sum(-1)
 kl=(p*(lp-lq)).sum(-1)
 residual=center-v.gather(-1,y[...,None]).squeeze(-1)
 fisher=.5*(p*(v-center[...,None]).square()).sum(-1)
 span=v.amax(-1)-v.amin(-1)
 nll=(lp-lq).gather(-1,y[...,None]).squeeze(-1)
 return t.stack([nll,kl,residual,fisher,span**3/6],-1)
if __name__=='__main__':
 t.set_num_threads(1)
 t.manual_seed(272)
 for n in [2,17,2046]:
  z=t.randn(80,n,dtype=t.double)
  s=t.randn_like(z)
  y=t.randint(0,n,(80,))
  for scale in [0,1e-4,.1,1,8]:
   q=z+scale*s
   a=decompose(z,q,y)
   loss,kl,linear,quad,bound=a.T
   t.testing.assert_close(loss,kl+linear,atol=2e-12,rtol=1e-10)
   assert (kl>=-1e-12).all() and ((kl-quad).abs()<=bound+2e-12).all()
   t.testing.assert_close(a,decompose(z+7,q-13,y),atol=1e-10,rtol=1e-10)
   t.testing.assert_close(loss,t.nn.functional.cross_entropy(q,y,reduction='none')-t.nn.functional.cross_entropy(z,y,reduction='none'))
 print('1200 cases passed across 3 vocabulary sizes, 5 perturbation scales and independent additive logit shifts.')
