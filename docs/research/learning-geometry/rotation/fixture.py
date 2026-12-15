from polar import *
import itertools
t.manual_seed(1814)
for dtype in [t.float32,t.float64]:
 err=1e-6 if dtype==t.float32 else 1e-12
 phase=t.rand(128,1,dtype=dtype)*6
 origin=phase+t.tensor([0,-t.pi/2],dtype=t.double)
 theta=t.rand(128,2,dtype=dtype)-.5
 r=t.rand(128,2,dtype=dtype)+1
 ref=t.zeros(128,10,dtype=dtype)
 def put(c,a,n):c[:,:4]=(t.stack([a.cos(),a.sin()],-1)*n[...,None]).flatten(-2)
 put(ref,origin,t.ones_like(r))
 c=t.randn_like(ref)
 put(c,origin+theta,r)
 for s in itertools.product('01',repeat=3):
  tag=''.join(s);h=c.clone();project(h,ref,tag)
  assert t.equal(h[:,6:],c[:,6:]) and not h[:,4:6].any()
  v=h[:,:4].reshape(-1,2,2).double()
  mag=v.norm(dim=-1)
  a=t.atan2(v[...,1],v[...,0])-origin
  a=t.atan2(a.sin(),a.cos())
  assert (mag-(r if s[0]=='1' else 1)).abs().max()<err
  assert (a.mean(-1)-(theta.mean(-1) if s[1]=='1' else 0)).abs().max()<err
  assert (a.diff()-(theta.diff() if s[2]=='1' else 0)).abs().max()<err
  k=h.clone();project(k,ref,tag)
  assert (k-h).abs().max()<err
print('2048 projections passed')
