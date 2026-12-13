from run import *
t.manual_seed(4920)
W=t.randn(29,11,dtype=t.double)
def sample(n):return t.cat([t.randn(n,8,10,dtype=t.double),t.ones(n,8,1,dtype=t.double)],2),t.randint(29,(n,8))
h,y=sample(12);x,_=sample(10);x=x.flatten(0,1)
A=build(W,h,y)
v,s,g=steps(W,A,x)
p=(x@W.T).softmax(1)
for u in v[1]:
 q=(x@(W+u).T).softmax(1)
 assert abs((p*(p.log()-q.log())).sum(1).mean()-1e-6)<1e-10
rare=t.arange(29)<6
r=measure(W,h.flatten(0,1),y.flatten(),rare,v.flatten(0,1))
def nll(w):
 z=h@w.T
 return t.nn.functional.cross_entropy(z.flatten(0,1),y.flatten())
for k,u in enumerate(v.flatten(0,1)):
 assert abs(nll(W)-nll(W+u)-r[k,:,0].mean())<1e-10
print('Direct matrix update, KL and loss checks passed.')
