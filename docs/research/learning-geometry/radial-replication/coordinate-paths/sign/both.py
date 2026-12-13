import numpy as np
def match(G,u,z,individual=False,flip=1):
 c=z@u
 q=z-c*u
 r=np.linalg.norm(q)
 if r<abs(c) or r<1e-12:return None
 e=q/r;a=c/r
 constraints=np.stack([u,e,G@e] if individual else [u,e])
 _,sing,V=np.linalg.svd(constraints,full_matrices=True)
 Q=V[np.sum(sing>max(sing)*1e-12):].T
 assert Q.shape[1]>1
 vals,axes=np.linalg.eigh(Q.T@G@Q)
 left,right=(a*a)*(e@G@e)+(1-a*a)*vals[[0,-1]]
 goal=u@G@u
 t=np.clip((goal-left)/(right-left),0,1) if right>left else 0
 v=Q@(axes[:,0]*np.sqrt(1-t)+flip*axes[:,-1]*np.sqrt(t))
 d=np.array([a*e+sign*np.sqrt(1-a*a)*v for sign in (1,-1)])
 edits=z-c*d
 np.testing.assert_allclose(edits@u,c,atol=1e-9)
 np.testing.assert_allclose(np.linalg.norm(edits,axis=1),r,atol=1e-9)
 np.testing.assert_allclose(np.linalg.norm(edits-z,axis=1),abs(c),atol=1e-9)
 observed=np.diag(d@G@d.T)
 np.testing.assert_allclose(observed.mean(),np.clip(goal,left,right),atol=1e-9)
 if individual:np.testing.assert_allclose(observed[0],observed[1],atol=1e-9)
 return left,goal,right,observed,d
if __name__=='__main__':
 rng=np.random.default_rng(48111)
 u=np.eye(6)[0];z=np.array([.6,1,0,0,0,0])
 for val in (0,2,8):
  G=np.diag([val,1,1,2,3,4])
  result=match(G,u,z)
  print('min, goal, max, attained',*result)
  assert (result[0]<=val<=result[2])==(val==2)
 for j in range(200):
  X=rng.normal(size=(32,24))
  G=X.T@X/32
  u=rng.normal(size=24);u/=np.linalg.norm(u)
  z=rng.normal(size=24)
  full=match(G,u,z);strict=match(G,u,z,True)
  assert full[0]<=strict[0]+1e-9 and full[2]>=strict[2]-1e-9
 print('200 positive semidefinite fixtures passed in each mode')
