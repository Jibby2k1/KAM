from inspect_row import *
t.set_num_threads(2)
t.manual_seed(8981)
maximum=0
for i in range(24):
 x=t.randn(16,256,dtype=t.double)
 y=x*(.5+t.rand(16,1,dtype=t.double))+.3*t.randn_like(x)
 z,b,g=edits(x,y)
 X,Y,B,R,L=[s.log_softmax(-1) for s in z]
 loss=-X-Y+B+R
 cov=((B.exp()-X.exp())*(R.exp()-X.exp())/X.exp()).sum(-1)
 maximum=max(maximum,float((loss-cov.log1p()[:,None]).abs().max()))
 assert maximum<1e-12
print('98304 candidate labels checked. Maximum error',maximum)
