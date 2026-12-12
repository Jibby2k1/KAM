import torch as t, math, copy
from decoder import Decoder
t.set_num_threads(1)
t.set_default_dtype(t.float64)
def forward(self,x):
 b,l,d=x.shape
 q,k,v=self.qkv(self.norm(x)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
 z=q@k.transpose(-1,-2)-.5*self.theta.exp()[None,:,None,None]*k.square().sum(-1).unsqueeze(-2)
 a=(z/math.sqrt(d//3)).masked_fill(self.future[:l,:l],-t.inf).softmax(-1)
 h=x+self.out((a@v).transpose(1,2).reshape(b,l,d))
 return h+self.ff(h)
def blocks(m):return [m.body[0],m.body[1]]
def errors(m):
 for h in blocks(m):
  g=sum((p.grad*p).reshape(3,3,-1).sum(-1) for p in h.qkv.parameters())
  yield (h.theta.grad-.5*(g[1]-g[0])).abs().max().item()
def step(m,learn,x,y):
 opt=t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
 z=m(x)[0]
 loss=t.nn.functional.cross_entropy(z.flatten(0,1),y.flatten())
 loss.backward()
 e=max(errors(m))
 if not learn:
  for h in blocks(m):h.theta.grad=None
 t.nn.utils.clip_grad_norm_(m.parameters(),1.)
 opt.step()
 return z.detach(),m(x)[0].detach(),e
for seed in [1,2,3]:
 t.manual_seed(seed)
 m=Decoder()
 for i,h in enumerate(blocks(m)):
  h.theta=t.nn.Parameter(t.tensor([.25,1.,4.]).roll(i).log())
  h.forward=forward.__get__(h)
 x,y=t.randint(0,2046,(2,3,21))
 a,b,c=[copy.deepcopy(m) for _ in range(3)]
 with t.no_grad():
  for h in blocks(b):
   scale=(.5*h.theta).exp()
   for p in h.qkv.parameters():
    r=p.reshape(3,3,-1)
    r[0].div_(scale[:,None])
    r[1].mul_(scale[:,None])
   h.theta.zero_()
 u,v,e=step(a,False,x,y)
 w,z,f=step(b,False,x,y)
 r,s,g=step(c,True,x,y)
 assert t.equal(u,r)
 diff=(u-w).abs().max().item()
 assert max(diff,e,f,g)<1e-12
 def rms(delta):return delta.square().mean().sqrt().item()
 assert rms(v-z)>1e-7 and rms(v-s)>1e-7
 print(seed,diff,max(e,f,g),rms(v-z),rms(v-s))
