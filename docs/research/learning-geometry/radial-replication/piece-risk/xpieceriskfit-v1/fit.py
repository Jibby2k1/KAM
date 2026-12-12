from pathlib import Path
import sys,json,hashlib,csv
sys.path[:0]=['../xpiecebit-v1','../xpiecemass-v1']
from pieces import table
from evaluate import smooth,V,wb
import numpy as np
def get(split):
 folder='../xradial-'+('online' if split in ('bills','c4') else 'scale')+'-v1/'
 x=np.load(folder+split+'.npy')
 return x[-4096:] if split.endswith('held') else x
def load():
 groups=[np.concatenate([get(s) for s in names]) for names in [('newsfit','medfit'),('newsheld','medheld'),('bills',),('c4',)]]
 assert [len(z) for z in groups]==[32768,8192,1522,2048]
 seen=set()
 for z in groups:
  codes={hashlib.sha256(row.astype('<i4').tobytes()).digest() for row in z}
  print(len(z),len(codes),len(codes&seen))
  assert not codes&seen
  seen.update(codes)
 return groups
def split(x):
 return [x[:,j:j+142].astype(np.int64).flatten() for j in (7,8,9)]
def predict(train,x):
 a,b,y=split(train);l,r,t=split(x);f=table()
 def flag(p,c):return f[p,1]&f[c,0]
 counts=np.bincount((2*b+flag(a,b))*V+y,minlength=V*V*2).reshape(V,2,V)
 allc=counts.sum(1)
 C=smooth(allc,(allc.sum(0)+.5)/(y.size+V/2))
 D=smooth(allc,C)
 q=flag(l,r).astype(int)
 base,alpha=wb(b*V+a,y,r*V+l,t)
 P=base+alpha*C[r,t]
 out=np.stack([P]*4)
 for k in [0,1]:
  bit=counts[:,k];S=bit>0
  B=smooth(bit,C)
  use=q==k
  out[1,use]=(base+alpha*B[r,t])[use]
  for i,X in [(2,B),(3,D)]:
   mass=(S*X).sum(1)
   Y=np.where(S,X*((S*C).sum(1)/np.where(mass==0,1,mass))[:,None],C)
   assert np.max(abs(Y.sum(-1)-1))<1e-12
   out[i,use]=(base+alpha*Y[r,t])[use]
 miss=counts[r,q,t]==0
 assert np.all(out[2:,miss]==P[miss]) and (out>0).all()
 return out
def select(p,q):
 r=q/p-1
 deriv=lambda t:float(-(r/(1+t*r)).mean())
 if deriv(0)>=0:return 0.
 if deriv(1)<=0:return 1.
 lo,hi=0.,1.
 for _ in range(60):
  mid=(lo+hi)/2
  if deriv(mid)>0:hi=mid
  else:lo=mid
 return (lo+hi)/2
if __name__=='__main__':
 train,dev,*_=load()
 probs=predict(train,dev)
 weights=[select(probs[0],a) for a in probs]
 print(weights)
 with open('selection.json','x') as f:json.dump(weights,f)
