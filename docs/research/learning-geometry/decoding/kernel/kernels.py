import csv,hashlib,itertools,os
from pathlib import Path
from collections import defaultdict
import numpy as np
os.umask(0o077)
src=Path('../fit')
assert __debug__
for f in [Path('LOCK.sha'),Path('RUN.sha'),src/'CLOSED.sha']:
 for line in f.read_text().splitlines():
  h,n=line.split(maxsplit=1)
  assert hashlib.sha256((f.parent/n).read_bytes()).hexdigest()==h
X=np.array(list(itertools.product([-1.,1.],repeat=8)))
U=X[:,0]*X[:,1]
like=np.outer(U,U)>0
widths=np.array([.25,.5,1.,2.])
units={}
with open('../reader/units.csv') as f:
 for d in csv.DictReader(f):
  if d['world']=='plus' and d['shift']=='neutral':
   key=int(d['block']),int(d['start']),int(d['step']),d['arm']
   assert key not in units
   units[key]=np.log(2)-float(d['free_nll'])
assert len(units)==720
def center(z):return z-z.mean(0)
def white(z):
 # Use QR after equilibration for numerical stability.
 h=center(z)
 q,r=np.linalg.qr(h/np.linalg.norm(h,axis=0))
 assert np.min(abs(np.diag(r)))>1e-10
 return 16*q
def dist(z):
 h=center(z)
 v=(h*h).sum(1)
 d=v[:,None]+v[None,:]-2*(h@h.T)
 assert d.min()>-1e-9
 return np.maximum(0,d)/d.mean()
def deps(d):
 # Squared Gaussian with scale t times RMS distance. Use two group totals.
 D=np.exp(-d/.25**2)
 data=[]
 for t in widths:
  if t!=.25:D=np.sqrt(np.sqrt(D))
  total=D.sum()
  same=D[like].sum()
  data.append(np.log1p(.36*(2*same/total-1)))
 return np.array(data)
def explicit(z):
 # 1280 equiprobable labelled atoms. Form the two trace-one Gram matrices.
 ix=np.repeat(np.arange(256),5)
 lab=np.where(np.tile(np.arange(5),256)<4,U[ix],-U[ix])
 assert lab.mean()==0
 d=dist(z[ix])
 labmat=(lab[:,None]==lab[None,:])
 H=lambda A:-np.log(np.sum(A*A))
 result=[]
 for t in widths:
  K=np.exp(-d/(2*t**2))/len(d)
  joint=K*labmat
  assert abs(np.trace(joint)-1)<1e-12
  result.append(H(labmat/len(d))+H(K)-H(joint))
 return np.array(result)
store=defaultdict(lambda:np.full((24,3,4),np.nan))
errs={}
def check(k,v,eps=1e-9):
 err=abs(v).max()
 assert err<eps,(k,err)
 errs[k]=max(errs.get(k,0),err)
flip=np.tile([10.,.1],4)
analytic=np.log1p(.36*np.tanh(1/(8*widths**2))**2)
DX=dist(X)
check('analytic',deps(DX)-analytic)
for j in range(24):
 with np.load(src/f'fits/{j}.npz') as f:theta=f['theta']
 for h,step in enumerate([0,1,16,32,96]):
  for a,arm in [(0,'BO'),(2,'BW')]:
   for start in range(3):
    v=theta[h,0,start,a]
    Z=np.c_[X,np.ones(256)]@v[:72].reshape(9,8)
    prod=lambda u:u*np.roll(u,-1,1)
    score=lambda u,k:(u@k+prod(u)@np.tanh(v[80:]))/np.sqrt(8.)
    Z1=Z*flip
    check('predictions',score(Z,v[72:80])-score(Z1,v[72:80]/flip))
    check('product',prod(Z)-prod(Z1))
    F=np.c_[Z,prod(Z)]
    G=np.c_[Z1,prod(Z1)]
    d0=dist(white(Z)); d1=dist(white(F)); d2=dist(white(G))
    check('affine',d0-DX)
    check('joint',d1-d2)
    for key,d in [('z',dist(Z)),('z_white',d0),('joint',dist(F)),('joint_scaled',dist(G)),('joint_white',d1),('scaled_white',d2)]:
     val=deps(d)
     assert min(val)>-1e-9 and max(val)<np.log(1.36)+1e-9
     if key=='z_white':check('affine_information',val-analytic)
     if key=='joint' and j==start==0 and step in [0,96]:
      check('explicit',val-explicit(F))
     store[step,arm,key][j,start]=val
    store[step,arm,'optimum'][j,start]=units[j,start,step,arm]
print(errs,'\nWhitened affine result',analytic)
with open('summary.csv','x',newline='') as f:
 writer=csv.writer(f)
 writer.writerow('step arm representation width measure change_from_init corr_with_oracle'.split())
 for (s,a,k),V in sorted(store.items()):
  assert np.isfinite(V).all()
  for i,width in enumerate(widths):
   u=V[:,:,i].ravel()
   v=store[s,a,'optimum'][:,:,i].ravel()
   r=float(np.corrcoef(u,v)[0,1]) if np.std(u)>1e-9 else ''
   writer.writerow([s,a,k,width,u.mean(),u.mean()-store[0,a,k][:,:,i].mean(),r])
  if s in [0,32,96] and a=='BW':print(s,k,V.mean((0,1)))
with open('controls.csv','x',newline='') as f:
 writer=csv.writer(f)
 writer.writerow('step arm width mean_signed_shift mean_absolute_shift max_absolute_shift'.split())
 for s,a in itertools.product([0,1,16,32,96],['BO','BW']):
  diff=store[s,a,'joint_scaled']-store[s,a,'joint']
  for i,t in enumerate(widths):
   d=diff[:,:,i]
   writer.writerow([s,a,t,d.mean(),abs(d).mean(),abs(d).max()])
