from gradient import *
t.set_num_threads(1)
t.manual_seed(195)
x=t.randn(40,8,dtype=t.float64)
w=t.randn(29,8,dtype=t.float64,requires_grad=True)
y=t.randint(29,(40,))
rare=t.arange(29)<6
z=x@w.T
loss=t.nn.functional.cross_entropy(z,y)
d=gradient(x,y,z.softmax(1))
t.testing.assert_close(-t.autograd.grad(loss,w,retain_graph=True)[0],d)
g=t.stack([z[:,~rare].logsumexp(1),z[:,rare].logsumexp(1)],1)
event=t.nn.functional.cross_entropy(g,rare[y].long())
e=-t.autograd.grad(event,w)[0]
dirs=unit(t.randn(12,29,8,dtype=t.float64))*.01
result,base=probe(x,y,z,rare,dirs)
for k,u in enumerate(dirs):
 r=result[k].mean(0)
 for i,s in enumerate((1,-1)):
  t.testing.assert_close(r[i],loss-t.nn.functional.cross_entropy(x@(w+s*u).T,y),atol=1e-12,rtol=0)
 for i,v in enumerate([d,e,d-e]):t.testing.assert_close(r[2+i],(v*u).sum(),atol=1e-12,rtol=0)
print('Autograd and forward checks passed for 12 directions, both signs and all derivative terms')
