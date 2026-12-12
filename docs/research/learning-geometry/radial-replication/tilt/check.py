from scale import *
t.set_num_threads(1)
t.manual_seed(14)
x=t.randint(0,2046,(7,151))
y=x.clone();y[:,57:]=33
m=make(192,'dot',99,'cpu')
d=t.randn(2046,dtype=t.double);d[32:]=0
def test(x,n):
 lp=m(x[:,:n])[0].double().log_softmax(-1)
 return measure(lp,d,x[:,1:n+1],.8)
for z in [x,y]:
 full,err=test(z,150)
 assert err[:3].max()<1e-9 and err[3]>-1e-10
t.testing.assert_close(test(x,56)[0],test(y,56)[0])
lp=t.randn(4,22,2046,dtype=t.double).log_softmax(-1)
a=fit(lp,d,x[:4,1:23])
vals,_=measure(lp,d,x[:4,1:23],a)
assert vals.mean(0)[2]<=vals.mean(0)[:2].min()+1e-5
print('Synthetic prefix, algebra, support and optimizer checks passed')
