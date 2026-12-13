import torch as t
labels='GCVHM W F'.replace(' ','')
@t.no_grad()
def project(x,h):
 return x.transpose(1,2).reshape(-1,192).T@h.flatten(0,1)
@t.no_grad()
def pretend(w,s,g,j,lr,rate,grad,patch=None):
 m=s['exp_avg'][192:384] if j else t.zeros_like(w)
 v=s['exp_avg_sq'][192:384] if j else t.zeros_like(w)
 def denom(z):
  return v.expand_as(z).mul(.95).addcmul_(z,z,value=.05).sqrt().div_((1-.95**(j+1))**.5).add_(1e-8)
 a=lr/(1-.9**(j+1))
 def replay(z):
  return w.expand_as(z).mul(1-lr*.01).addcdiv_(m.expand_as(z).lerp(z,.1),denom(z),value=-a)
 c=g*rate
 d=denom(c)
 p=m.expand_as(c).lerp(c,.1)
 u=a*p/d
 stages=[g,c,(a*.1)*c/d,(a*.1)*c/denom(grad),u,u+lr*.01*w,w-replay(c)]
 if patch is not None:
  hist=w.mul(1-lr*.01).addcdiv_(m.mul(.9),denom(grad),value=-a)
  patch.extend([replay(c),stages[2][0]-stages[2][1],stages[5][0]-stages[5][1],t.stack([hist,replay(grad)])])
 def sums(z):
  x,y=z.double().unbind()
  return t.stack([x.square().sum(),y.square().sum(),(x*y).sum(),(x-y).square().sum()])
 return replay(grad),t.stack([sums(z) for z in stages])
