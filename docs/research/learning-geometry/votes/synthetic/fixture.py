from train import *
from calibrate import calibrate
from reduce import score,reduce
test=300
fitdata,cost=fit(test)
cal=calibrate(test,fitdata)
V=score(test,fitdata,cal)
assert V.shape==(2,5,4,16,17)
summary,dec=reduce(np.stack((V,V)))
assert len(summary)==480 and len(dec)==24
L,P,y,p,u=panel(test,1)
v=fitdata['theta'][0]
g=gradient(v,L,y)
def loss(z):
 a=raw(z,L)
 return (np.logaddexp(0,a)-y[:,None]*a).mean(-1)+.005*(z*z).sum(-1)
eps=1e-5
largest=0.
for i in range(27):
 d=eps*np.eye(27)[i]
 largest=max(largest,np.max(abs((loss(v+d)-loss(v-d))/(2*eps)-g[...,i])))
assert largest<1e-8
assert abs(fitdata['theta'][1]-(v-.03*g/(abs(g)+1e-8))).max()<1e-10
assert abs(V[0,0,0,0,9]+V[0,0,0,2,9])<1e-12
assert (V[:,:,:,11,11]==V[:,:,:,11,0]).all()
for i in range(3):
 a=panel(test,3,.125);b=panel(test,3,.875)
 assert all(np.array_equal(a[k],b[k]) for k in range(1,5))
 assert (np.delete(a[0],13,axis=1)==np.delete(b[0],13,axis=1)).all()
print('Nonstudy block only. Full fixture including all 27 finite differences and Adam step passed.',largest)
