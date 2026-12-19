"""Frozen features, exact enumeration. Run inside this directory on CPU."""
import csv, itertools, hashlib, sys, os
from pathlib import Path
import numpy as np
os.umask(0o077)
assert __debug__
src=Path('../fit').resolve()
for f in (Path('LOCK.sha'),Path('RUN.sha'),src/'CLOSED.sha'):
 for line in f.read_text().splitlines():
  h,n=line.split(maxsplit=1)
  assert hashlib.sha256((f.parent/n).read_bytes()).hexdigest()==h
sys.path.insert(0,str(src))
import common as C
from calibrate import calib
X=np.array(list(itertools.product([-1.,1.],repeat=8)))
a,b=np.triu_indices(8,1)
P=X[:,a]*X[:,b]
U=P[:,0]
A=np.c_[np.ones(256),X]
assert np.array_equal(A.T@P,np.zeros((9,28)))
assert np.array_equal(P.T@P/256,np.eye(28))
laws=dict(reversed=.125,neutral=.5,familiar=.875)
masses={s:np.where(X[:,2]==U,r,1-r)/128 for s,r in laws.items()}
maxerr={}
def check(name,v,tol=1e-10):
 err=float(np.max(abs(v)))
 assert err<tol,(name,err)
 maxerr[name]=max(maxerr.get(name,0.),err)
def risk(t,l,w):
 return w@(np.logaddexp(0,l)-t*l)
def newton(F,t,w,reg=0.):
 # F orthonormal on the uniform cube for exact laws. Ridge rows are rescaled separately.
 bt=np.zeros(F.shape[1])
 for _ in range(30):
  g=F@bt
  s=C.prob(g)
  d=F.T@(w*(s-t))+reg*bt
  if np.max(abs(d))<2e-14:
   check('moment',d)
   return bt
  delta=np.linalg.solve(F.T@((w*s*(1-s))[:,None]*F)+reg*np.eye(len(d)),d)
  v=risk(t,g,w)+.5*reg*(bt@bt)
  for k in range(30):
   h=bt-delta*(.5**k)
   if risk(t,F@h,w)+.5*reg*(h@h)<=v+1e-14:
    bt=h
    break
  else:raise AssertionError('line search')
 raise AssertionError('convergence')
def indices(x):
 return (((x+1)/2)@(2**np.arange(7,-1,-1))).astype(int)
def get_data(j):
 cwd=Path.cwd()
 try:
  os.chdir(src)
  fit=C.panel(j,0)
  dev=C.panel(j,1)
 finally:os.chdir(cwd)
 i,k=indices(fit[0]),indices(dev[0])
 assert np.array_equal(X[i],fit[0]) and np.array_equal(X[k],dev[0])
 return fit,dev,i,k
units=[]; heads=[]; minsing=1e20

for j in C.blocks:
 fit,dev,i,k=get_data(j)
 y,ydev=fit[1],dev[1]
 with np.load(src/f'fits/{j}.npz') as ds: theta=ds['theta']
 with np.load(src/f'cal/{j}.npz') as ds: scales=ds['coeff']
 ridge=C.refs(fit,X)[:,0]
 probs=.5+np.array([.3,-.3,0,.3])[:,None]*U
 q=probs.T
 def refits(Q,m):
  # rows of F are the entire cube. Select training data by index. Each reader fit uses one law.
  out={}
  for linear in [False,True]:
   F=np.column_stack([np.ones(256)*2,X if linear else X[:,:0],P@Q])/np.sqrt(32.)
   D=F[i]
   w=np.ones(len(i))/len(i)
   v=np.linalg.solve(D.T@D/len(i)+.01*np.eye(F.shape[1]),D.T@(y[m]-.5)/len(i))
   r=np.clip(.5+F@v,.01,.99)
   out['sq'+str(int(linear))]=np.log(r/(1-r))
   out['ce'+str(int(linear))]=F@newton(D,y[m],w,.0025)
  return out
 jobs=[]
 for m,world in enumerate(C.worlds):
  fixed=refits(np.eye(28),m)
  check('ridge_logit',fixed['sq0']-ridge[m])
  target=q[:,m]
  true=np.log(target/(1-target))
  for start in range(3):
   for h,step in enumerate(C.steps):
    for arm_idx in (0,2):
     t=theta[h,m,start,arm_idx]
     arm=C.arms[arm_idx]
     W=t[:72].reshape(9,8)
     Z=np.c_[X,np.ones(256)]@W
     sv=np.linalg.svd(W[:8],compute_uv=False)[-1]
     minsing=min(sv,minsing)
     assert sv>1e-10 and np.unique(Z,axis=0).shape[0]==256
     H=Z*np.roll(Z,-1,1)
     # Quartic sample moments are unnecessary. Use exact Walsh coordinates.
     B=P.T@H/256
     Q,R=np.linalg.qr(B)
     assert np.min(np.abs(R.diagonal()))>1e-9
     F=np.c_[A,P@Q]
     check('white',F.T@F/256-np.eye(17))
     code=np.c_[np.ones(256),Z,H]
     perm=np.arange(16,-1,-1)
     l=np.r_[0.,t[72:80],np.tanh(t[80:])]/np.sqrt(8.)
     raw=C.score(t,X)
     check('restore',code[:,perm]@l[perm]-raw)
     check('feature_span',F@(F.T@code/256)-code)
     d,e=scales[h,m,start,arm_idx]
     net=d*raw+e
     capture=Q[0]@Q[0]
     if step==0 and arm_idx==0: initial=refits(Q,m)
     key=(j,start,step,world,arm)
     for shift,w in masses.items():
      check('balanced',w@target-.5)
      opt=F@newton(F,target,w)
      H0=risk(target,true,w)
      netloss=risk(target,net,w)
      oracle=risk(target,opt,w)
      residual=oracle-H0
      freegap=netloss-oracle
      p=C.prob(opt)
      kl=risk(p,net,w)-risk(p,opt,w)
      check('divergence',freegap-kl)
      assert min(freegap,residual)>-1e-11
      if m==2:check('null_oracle',oracle-np.log(2))
      units.append((*key,shift,sv,capture,H0,np.log(2)-H0,netloss,oracle,residual,freegap))
     if step in (32,96):
      # Same fit/development observations for every family.
      for label,entry in [('frozen',refits(Q,m)),('initial',initial),('full',fixed)]:
       for typ,v in entry.items():jobs.append((key,label,typ,v,m))
 # Calibration by masked broadcast, using the same function as the original training study.
 raw=np.stack([u[3] for u in jobs])
 mm=np.array([u[4] for u in jobs])
 # calibrate only one world per row while preserving row correspondence
 coeffs=np.empty((len(raw),2))
 for m in range(4):
  logits=raw[mm==m][:,k][None,None,None,:,:]
  coeffs[mm==m]=calib(logits,ydev[m:m+1])[0].reshape(-1,2)
 for (key,label,typ,v,m),(s,bias) in zip(jobs,coeffs):
  if label=='full' and typ=='sq0':
   check('ridge_cal',np.array([s,bias])-scales[0,m,0,5])
  for shift,w in masses.items():
   heads.append((*key,shift,label,typ,risk(q[:,m],v*s+bias,w)))
 print(j+1,minsing,maxerr,flush=True) if j%6==5 else None
def write(name,header,rows):
 with open(name+'.csv','x',newline='') as f:
  c=csv.writer(f)
  c.writerow(('block start step world arm shift '+header).split())
  c.writerows(rows)
write('units','smallest_singular captured bayes mutual_info net_nll free_nll span_gap head_gap',units)
write('heads','features head nll',heads)
print('solves',len(units),'refit scores incl. references',len(heads))
