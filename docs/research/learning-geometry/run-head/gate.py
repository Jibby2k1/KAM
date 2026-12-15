import numpy as np
from pathlib import Path
def features(x):
 count=np.zeros(len(x),int);prior=np.full(len(x),-1,int)
 indices=[];keys=[];labels=[]
 for j in range(150):
  m=x[:,j]==32
  count=np.where(m,count+1,0)
  indices.extend(np.flatnonzero(m))
  keys.extend(count[m]*2047+prior[m]+1)
  labels.extend(x[m,j+1]==32)
  prior=np.where(m,prior,x[:,j])
 return np.array(indices),np.array(keys),np.array(labels)
def probs(train,test):
 _,k,v=train
 i,z,y=test
 def hist(kk,zz):
  n=max(kk.max(),zz.max())+1
  return np.bincount(kk,minlength=n)[zz],np.bincount(kk,weights=v,minlength=n)[zz]
 a,b=hist(k//2047,z//2047)
 n,c=hist(k,z)
 r=(c+.5+4*(b+.5)/(a+1))/(n+5)
 assert ((r>0)&(r<1)).all()
 return r
def costs(x,reference):
 f=features(x)
 i,k,y=f
 p=probs(reference,f)
 return np.stack([np.bincount(i,weights=np.where(y,-np.log(p),0.),minlength=len(x)),np.bincount(i,weights=np.where(y,0.,-np.log1p(-p)),minlength=len(x))],1)
def get():
 x,a,b=[np.load('../spacecredit/'+f+'.npy') for f in ['transfer','articles','fresh']]
 t=features(x);assert t[-1].sum()==66605
 out=np.zeros((4096,2))
 for ix in np.random.default_rng(89302).permutation(len(x)).reshape(8,-1):
  train=np.ones(len(x),bool);train[ix]=False
  out[ix]=costs(x[ix],features(x[train]))
 scores=[costs(z,t) for z in [a,b]]
 assert not any(s[:,0].any() for s in scores)
 return out,*scores
