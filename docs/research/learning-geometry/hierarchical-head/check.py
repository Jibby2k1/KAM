from head import *
t.set_num_threads(1);t.manual_seed(111)
h=t.arange(2046)%256;sham=h[t.randperm(2046)];H=F.one_hot(h,256).float()
init=t.randn(102,12)/10
heads=[Offset(i,h,sham,init) for i in range(2,9)]
r=t.ones(256)/256
net=make('radial',7,'cpu').requires_grad_(False)
x=t.randint(0,2046,(32,9));proj=t.randn(96,5)/10
z,v=net(x);v=features(v.flatten(0,1),proj)
assert all(not a(v).any() for a in heads)
for a in heads:
 loss=objective(z.flatten(0,1)+a(v),x.flatten(),H,r,True)
 loss.backward()
 assert all(t.isfinite(p.grad).all() for p in a.parameters())
 with t.no_grad():
  for p in a.parameters():p.add_(.12*t.randn_like(p))
g=snapshots(heads,v,H)
np.testing.assert_allclose(g[:3,0],g[:3,1])
s=score(net,heads,proj,x,t.ones(32),t.ones(32,8),.95,h,H,t.ones(2046)*.04,r)
assert s.shape==(8,2,37) and (s[:,:,0]==32).all()
q=s[:,0,1:].reshape(8,9,4)
np.testing.assert_allclose(q[:,:5,0]-q[:,:5,1],np.repeat(q[:,0:1,0]-q[:,0:1,1],5,1),atol=4e-5)
print('Passed initialization, gradients, conditional odds, geometry, pooling')
