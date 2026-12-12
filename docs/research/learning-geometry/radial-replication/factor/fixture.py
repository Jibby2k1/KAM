from scale import *
t.manual_seed(241);t.set_num_threads(1)
q,k=[t.randn(32,3,17,64,dtype=t.float64,requires_grad=True) for _ in range(2)]
w=t.randn(32,3,17,17,dtype=t.float64).tril()
def deriv(a,j):
 z=score(q,k,a,j)
 return z.detach(),*t.autograd.grad((z*w).sum(),[q,k])
z,dq,base=deriv('detach',0)
for j in samples:
 a=-w.sum(-2)*k.norm(dim=-1)/8
 b=a.roll(1+(37*j+13)%31,0)
 for arm in arms:
  y,u,v=deriv(arm,j)
  assert t.equal(z,y) and t.equal(dq,u)
  d=v-base
  x=(d*k).sum(-1)/k.norm(dim=-1)
  plus=lambda v:t.where(v<0,-1.,1.)
  goal={'radial':a,'across':b,'sign':plus(b)*a.abs(),'size':plus(a)*b.abs()}
  t.testing.assert_close(d,x[...,None]*F.normalize(k,dim=-1))
  t.testing.assert_close(x.norm(),a.norm())
  if arm.startswith('angle'):
   t.testing.assert_close(cosine(x,a),cosine(goal[arm[5:].lower()],a))
  else:t.testing.assert_close(x,goal[arm])
print('36 gradient fixtures passed')
m=make(192,'radial',19101,'cpu')
opt=t.optim.AdamW(m.parameters(),lr=.001,foreach=False)
for step in range(2):
 w=t.randint(0,2046,(32,30))
 diagnose(m,w)
 ref,end=paired_step(m,opt,w)
 opt.zero_grad(set_to_none=True)
 loss=F.cross_entropy(m(w[:,:-1])[0].flatten(0,1),w[:,1:].flatten())
 loss.backward()
 p=m.body[0].qkv.weight
 assert t.equal(ref,p.grad[192:384])
 t.nn.utils.clip_grad_norm_(m.parameters(),1.)
 opt.step()
 assert t.equal(end,p[192:384])
print('AdamW counterfactual reproduced before and after first update')
