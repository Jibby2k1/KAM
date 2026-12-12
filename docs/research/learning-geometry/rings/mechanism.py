from evaluate import *
def trajectory(X,y,w):
 G=tr(X)@X/X.shape[1];W=np.stack([w,w]);path=[]
 for i in range(129):
  path.append(W.copy())
  p=sigmoid(mv(X,W));g=mv(tr(X),p-y)/X.shape[1]
  F=tr(X)@(X*(p[1]*(1-p[1]))[...,None])/X.shape[1]
  W[0]-=.48*solve(G,g[0])
  W[1]-=.12*solve(F+.02*G,g[1])
 return np.stack(path)
def match(X,y,path):
 loss=lambda w:ce(mv(X,w),y).mean(-1)
 costs=np.array([loss(w) for w in path])
 target=costs[32].max(0)
 hit=costs<=target+1e-14
 assert hit[:33].any(0).all()
 i=hit.argmax(0)
 assert (i>0).all()
 ix=np.indices(i.shape)
 a=path[i-1,*ix];b=path[i,*ix]
 for _ in range(42):
  m=(a+b)/2;high=(loss(m)>target)[...,None]
  a,b=np.where(high,m,a),np.where(high,b,m)
 assert abs(loss(m)-target).max()<1e-11
 return m,i,costs
def perpanel(W,x,wt):
 p=sigmoid(x[...,3]*np.log(9))
 def cost(z):return (ce(mv(x,z),p)*wt).sum(-1)
 def keep(linear,quad):return cost(W*np.array([1,linear,linear,1,quad,quad]))
 A,B,C,D=keep(0,0),keep(1,0),keep(0,1),keep(1,1)
 odd=(B-A+D-C)/2;even=(C-A+D-B)/2
 np.testing.assert_allclose(A+odd+even,D)
 return np.stack([D,A,odd,even])
if __name__=='__main__':
 d=dict(np.load('fits.npz'));X=d['X'];w=d['path'][0,0,0];out={}
 idx=np.random.default_rng(14103).integers(S,size=(12000,S))
 for tag,y in [('sample',d['y']),('oracle',sigmoid(X[...,3]*np.log(9)))]:
  path=trajectory(X,y,w)
  if tag=='sample':np.testing.assert_allclose(path[steps],d['path'][:,3:5,0],atol=1e-11)
  m,i,cost=match(X,y,path)
  out[tag+'cost']=cost;out[tag+'hit']=i;out[tag+'path']=path
  print(tag,'training',cost[32].mean(1),'matched step',i.mean(1))
  for k,(x,wt) in enumerate(panels_for(d['axis'])):
   if k==3:break
   for label,W in [('32',path[32]),('match',m),('128',path[128])]:
    z=perpanel(W,x,wt)
    if k<=1:assert np.min(z[0]-z[1])>=-1e-10
    out[tag+str(k)+label]=z
    gap=z[:,1]-z[:,0]
    print(k,label,(1000*gap.mean(-1)).round(3),np.round(1000*np.quantile(gap[0][idx].mean(1),[.025,.975]),3))
 np.savez_compressed('mechanism.npz',**out)
