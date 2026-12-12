import numpy as np,json,hashlib
from pathlib import Path
S=128
r=np.random.default_rng(14101)
names=['radial','cartesian','squeezed','rotation']
methods=['SGD','Adam','mapped','white','Fisher']
panels=['angles','radii','reversal','biased']
steps=[0,1,4,8,16,32,64,128]
def feat(theta,t):
 rad=np.sqrt(1+t/2)
 x,y=rad*np.cos(theta),rad*np.sin(theta)
 return np.stack([np.ones_like(x),x,y,2*(x*x+y*y-1),x*x-y*y,2*x*y],-1)
def transforms():
 A=np.tile(np.eye(6),(4,1,1))
 A[1,:,3:]=0
 A[1,0,3:5]=.5;A[1,3,3:5]=.25
 A[1,4,3:5]=[.5,-.5];A[1,5,5]=.5
 A[2,3,3]=.125
 A[3,3:,3:]=np.array([[1,1,1],[1,-1,0],[1,1,-2]]).T/np.sqrt([3,2,6])
 np.testing.assert_allclose(A[3].T@A[3],np.eye(6),atol=1e-14)
 return A
def sigmoid(z):return np.exp(-np.logaddexp(0,-z))
def inputs():
 axis=r.uniform(0,np.pi,(S,1))
 t=np.tile([-1.,1.],64)
 theta=axis+(t<0)*np.pi/2+r.normal(0,.28,(S,128))
 X=feat(np.hstack((theta,theta+np.pi)),np.tile(t,2))
 y=(r.random((S,256))<sigmoid(X[:,:,3]*np.log(9))).astype(float)
 w=r.normal(0,.02,(S,6))
 return X,y,w,axis
def panels_for(axis,N=256):
 t=np.repeat([-1.,1.],N)
 theta=np.tile((np.arange(N)+.5)*2*np.pi/N,2)
 from scipy.special import ndtri
 rev=axis+(t>0)*np.pi/2+np.tile(ndtri((np.arange(N//2)+.5)/(N//2))*.28,4)+np.tile(np.repeat([0,np.pi],N//2),2)
 for i in range(4):
  th=rev if i==2 else theta[None,:]+np.zeros_like(axis)
  x=feat(th,t*(.4 if i==1 else 1))
  weights=1+.6*t*np.cos(th-axis) if i==3 else np.ones_like(th)
  yield x,weights/weights.sum(1,keepdims=True)
def mv(A,w):return (A@w[...,None])[...,0]
def tr(A):return A.swapaxes(-1,-2)
def solve(A,b):return np.linalg.solve(A,b[...,None])[...,0]
def train(X,y,w):
 A=transforms()[:,None]
 B=np.linalg.inv(A)
 U=X@A
 G=tr(U)@U/X.shape[1]
 target=np.array([0,0,0,np.log(9),0,0])
 np.testing.assert_allclose(mv(U,mv(B,target)),np.broadcast_to(X[:,:,3]*np.log(9),U.shape[:-1]),atol=1e-13)
 x,y0=X[:,:,1],X[:,:,2]
 np.testing.assert_allclose(U[1],np.stack([np.ones_like(x),x,y0,x*x,y0*y0,x*y0],-1),atol=1e-14)
 V=np.broadcast_to(mv(B,w),(5,4,S,6)).copy()
 m=np.zeros_like(V[1:3]);v=m.copy()
 path=[];err=np.zeros(5);cond=[]
 for j in range(129):
  W=mv(A,V)
  if j==0:np.testing.assert_allclose(W,np.broadcast_to(w,W.shape),atol=1e-13)
  err=np.maximum(err,np.max(abs(W-W[:,0:1]),axis=(1,2,3)))
  assert np.max(abs(W[0,0]-W[0,3]))<1e-10
  assert np.max(abs(W[1,0]-W[2,0]))<1e-10
  p=sigmoid(mv(U,V))
  F=tr(U)@(U*(p[4]*(1-p[4]))[...,None])/X.shape[1]
  if j in steps:path.append(W.copy());cond.append(np.linalg.cond(F))
  if j==128:break
  g=mv(tr(U),p-y)/X.shape[1]
  V[0]-=.48*g[0]
  a=np.stack([g[1],mv(tr(B),g[2])])
  m=.9*m+.1*a;v=.999*v+.001*a*a
  delta=.05*m/(1-.9**(j+1))/(np.sqrt(v/(1-.999**(j+1)))+1e-8)
  V[1]-=delta[0];V[2]-=mv(B,delta[1])
  V[3]-=.48*solve(G,g[3])
  V[4]-=.12*solve(F+.02*G,g[4])
 assert np.isfinite(W).all() and max(err[2:])<1e-8
 print('path gaps',err,'Gram condition median',np.median(np.linalg.cond(G),1))
 return dict(path=np.stack(path),error=err,condition=np.stack(cond),gram=np.linalg.cond(G))
if __name__=='__main__':
 X,y,w,axis=inputs()
 d=train(X,y,w)
 np.savez_compressed('fits.npz',**d,X=X,y=y,axis=axis)
