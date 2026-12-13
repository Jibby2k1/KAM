from tap import tap,fields
import torch as t
t.set_num_threads(1)
for seed in range(5):
 t.manual_seed(seed)
 h=t.randn(3,17,192,dtype=t.double)
 w=t.randn(3*192,192,dtype=t.double,requires_grad=True)
 k=(h@w.T).reshape(3,17,3,3,64).permute(2,0,3,1,4)[1]
 x=t.randn_like(k)
 y=x+t.randn_like(k[...,:1])*k
 m=t.rand_like(k[...,0])
 out=tap(x,y,k,h,m)
 def backward(z):return t.autograd.grad(k,w,z,retain_graph=True)[0][192:384].reshape(3,-1)
 a,b=backward(x),backward(y)
 for key,v in zip(['xx','xy','yy'],[a*a,a*b,b*b]):
  t.testing.assert_close(out[:,fields.index(key)],v.sum(1),atol=1e-9,rtol=1e-12)
 cos=t.nn.functional.cosine_similarity(x,y,dim=-1)
 t.testing.assert_close(out[:,fields.index('turn')],(t.acos(cos)>t.pi/4).double().sum((0,2)))
print('All five multisequence, three-head projection and angle checks matched autograd and acos.')
