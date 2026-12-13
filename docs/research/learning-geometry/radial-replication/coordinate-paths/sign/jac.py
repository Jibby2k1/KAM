from train import *
from measure import local
def normalization(module,x):
 # derivative with rows as output coordinates
 c=x-x.mean()
 r=(c.square().mean()+module.eps).rsqrt()
 y=c*r
 return (module.weight*r)[:,None]*(t.eye(x.numel(),dtype=x.dtype,device=x.device)-(1+y[:,None]*y[None,:])/x.numel())
def jac(model,h):
 # last site of prefix only
 x=h[-1];d=x.numel()
 b=model.body[1];I=t.eye(d,dtype=x.dtype,device=x.device)
 Q,K,V=b.qkv(b.norm(h)).reshape(len(h),3,3,d//3).permute(1,2,0,3).unbind(0)
 q=Q[:,-1]
 dq,dk,dv=(b.qkv.weight@normalization(b.norm,x)).reshape(3,3,d//3,d).unbind(0)
 z=(K@q.unsqueeze(-1)).squeeze(-1)
 dz=K@dq
 factor=q
 if b.arm=='radial':
  z=z-K.square().sum(-1)*.5
  factor=q-K[:,-1]
 dz[:,-1,:]+=(factor.unsqueeze(1)@dk).squeeze(1)
 p=(z/math.sqrt(d//3)).softmax(-1)
 dp=p[...,None]*(dz-(p.unsqueeze(1)@dz))/math.sqrt(d//3)
 attended=(p.unsqueeze(1)@V).reshape(-1)
 da=(V.transpose(-1,-2)@dp+p[:,-1,None,None]*dv).reshape(d,d)
 r=x+b.out(attended);dr=I+b.out.weight@da
 w=b.ff[1](b.ff[0](r))
 slope=.5*(1+t.erf(w/math.sqrt(2)))+w*t.exp(-w*w/2)/math.sqrt(2*math.pi)
 du=(I+b.ff[3].weight@(slope[:,None]*b.ff[1].weight)@normalization(b.ff[0],r))@dr
 return model.vocab.weight@normalization(model.body[2],r+b.ff(r))@du
if __name__=='__main__':
 t.set_num_threads(1)
 for arch in ('dot','radial'):
  m=make(192,arch,100,'cpu').double().requires_grad_(False)
  for n in [1,2,96]:
   h=t.randn(n,192,dtype=t.float64)
   ref=t.func.jacfwd(local(m,h))(h[-1])
   t.testing.assert_close(jac(m,h),ref,atol=1e-10,rtol=1e-10)
   print(arch,n,float((ref-jac(m,h)).abs().max()))
