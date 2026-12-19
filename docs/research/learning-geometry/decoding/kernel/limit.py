"""Independent pair integral, analytic slope and broad-kernel convergence check."""
import csv,itertools
from pathlib import Path
import numpy as np
assert __debug__
X=1.-2*((np.arange(256)[:,None]>>np.arange(8))%2)
A=X[:,0]*X[:,1]
m=.6*A
p=.5+.5*m
src=Path('../fit')
with open('../reader/units.csv') as f:
 target={(int(z['block']),int(z['start']),int(z['step']),z['arm']):float(z['captured']) for z in csv.DictReader(f) if z['world']=='plus' and z['shift']=='neutral'}
with open('summary.csv') as f:
 prior={(int(z['step']),z['arm'],float(z['width'])):float(z['measure']) for z in csv.DictReader(f) if z['representation']=='joint_white'}
def mean(w,K):return w@(K@w)/len(w)**2
def run():
 err1=err2=err3=0
 widths=[.25,.5,1.,2.,8.,32.,128.]
 with open('limit.csv','x',newline='') as f:
  out=csv.writer(f);out.writerow(['step','arm','width','score','adjusted','true_capture','mae','maxerror'])
  for h,step in enumerate([0,1,16,32,96]):
   for a,name in [(0,'BO'),(2,'BW')]:
    stat=[];cap=[]
    for j in range(24):
     with np.load(src/f'fits/{j}.npz') as f1:v=f1['theta'][h,0,:,a]
     for start,w in enumerate(v):
      z=X@w[:64].reshape(8,8)+w[64:72]
      f0=np.c_[z,z*np.roll(z,-1,1)]
      u,s,vt=np.linalg.svd(f0-f0.mean(0),full_matrices=False)
      assert s[-1]>1e-7
      k=u@u.T*256
      r=k.diagonal()[:,None]+k.diagonal()[None,:]-2*k
      assert abs(r.mean()-32)<1e-10
      c=target[j,start,step,name]
      cap.append(c)
      err1=max(err1,abs(mean(A,k)-c))
      err2=max(err2,abs(-mean(m,r)-.72*c))
      vals=[]
      for width in widths:
       K=np.exp(-r/(32*width**2))
       vals.append(np.log(2*(mean(p,K)+mean(1-p,K))/K.mean()))
      stat.append(vals)
    stat=np.array(stat);cap=np.array(cap)
    for i,t in enumerate(widths):
     y=stat[:,i]
     if t<=2:err3=max(err3,abs(y.mean()-prior[step,name,t]))
     est=y*t*t/.0225
     delta=abs(est-cap)
     if t==128: assert delta.max()<.00015
     out.writerow([step,name,t,y.mean(),est.mean(),cap.mean(),delta.mean(),delta.max()])
 print('Max capture, derivative and matrix-score discrepancy',err1,err2,err3)
 assert max(err1,err2,err3)<1e-10
run()
