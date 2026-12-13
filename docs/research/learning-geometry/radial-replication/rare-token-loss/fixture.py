from partition import *
t.manual_seed(12);t.set_num_threads(1)
info=load('cpu')
z=t.randn(32,150,2046,dtype=t.double)*4
y=t.randint(0,2046,(32,150))
a=y%2==0
r=info[0]<2
diag=fit(z[:,:,r].logsumexp(-1)-z[:,:,~r].logsumexp(-1),r[y])
assert abs(diag[1]-diag[3])<1e-9
for v in (0.,4.):
 q=z+r.double()*v
 x=block(q,y,a,info)[0]
 h=-q.log_softmax(-1).gather(-1,y[...,None]).squeeze(-1)
 t.testing.assert_close(x[0,1],h.sum())
 t.testing.assert_close(x[-1,1],h[r[y]].sum())
 t.testing.assert_close(x[1:6].sum(0),x[0])
 t.testing.assert_close(x[:,1],x[:,2]+x[:,3])
 t.testing.assert_close(x[:,1],x[:,4]+x[:,5])
 if v:t.testing.assert_close(x[:,5],before)
 before=x[:,5]
print('Passed direct losses, frequency partition, binary event, dev matching and invariance.')
