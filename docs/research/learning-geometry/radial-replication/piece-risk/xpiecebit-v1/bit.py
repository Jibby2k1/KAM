from pieces import sources,table,lengths
import numpy as np, csv,hashlib
from pathlib import Path
V=2046
def data():
 flags=table()
 parts={}
 for name,x in sources():
  if name not in ('newsfit','medfit','xsum','arxiv'):continue
  mask=np.load('../xpiecelearn-v1/'+name+'-span.npy')
  np.testing.assert_array_equal(lengths(x[:,:-1],flags),mask)
  a,b,c=[x[:,i:i+142].astype('int64').ravel() for i in (7,8,9)]
  np.testing.assert_array_equal(flags[b,0]&flags[a,1],(mask[:,8:]>1).ravel())
  parts[name]=np.stack([a,b,c])
 return flags,np.concatenate([parts[k] for k in ['newsfit','medfit']],1),np.concatenate([parts[k] for k in ['xsum','arxiv']],1)
def wb(key,y,test,target):
 # For training count N and T observed types, q=(n+T*q_parent)/(N+T).
 z=key*V+y
 pairs,count=np.unique(z,return_counts=True)
 types=np.bincount(pairs//V,minlength=max(key.max(),test.max())+1)
 n=np.bincount(key,minlength=types.size)
 q=test*V+target
 idx=np.searchsorted(pairs,q).clip(max=len(pairs)-1)
 obs=np.where(pairs[idx]==q,count[idx],0)
 denom=(n+types)[test]
 return obs/np.maximum(denom,1),np.where(denom==0,1,types[test]/np.maximum(denom,1))
def main():
 flags,(a,b,y),(l,r,target)=data()
 print('checked masks',len(y),len(target),flush=True)
 u=(np.bincount(y,minlength=V)[target]+.5)/(y.size+V/2)
 base,weight=wb(b,y,r,target)
 C=base+weight*u
 top,coef=wb(b*V+a,y,r*V+l,target)
 P=top+coef*C
 def added(flag):
  k=2*b+(flags[b,0]&flag[a]);q=2*r+(flags[r,0]&flag[l])
  z,w=wb(k,y,q,target)
  B=z+w*C
  H=top+coef*B
  np.testing.assert_allclose(H-P,coef*(B-C),rtol=1e-9,atol=1e-15)
  return -np.log(B),-np.log(H)
 B,H=added(flags[:,1])
 rng=np.random.default_rng(45071)
 R=0;RH=0
 for i in range(16):
  g,h=added(rng.permutation(flags[:,1]));R+=g/16;RH+=h/16
 L=np.stack([-np.log(C),B,R,-np.log(P),H,RH])
 assert np.isfinite(L).all()
 seen=coef!=1
 totals=np.stack([(L*mask).reshape(6,2,64,-1).mean(-1) for mask in [~seen,seen]])
 coverage=seen.reshape(2,64,-1).mean(-1)
 np.savez_compressed('blocks.npz',loss=totals,seen=coverage)
 rng=np.random.default_rng(45072)
 w=rng.multinomial(64,np.full(64,1/64),50000)/64
 with open('results.csv','w') as f:
  writer=csv.writer(f);writer.writerow('panel seen C B R P H RH comparison mean lo hi unseen_gain seen_gain'.split())
  for j,panel in enumerate(['XSum','arXiv']):
   for i,method in [(3,'P-H'),(5,'RH-H')]:
    d=totals[:,i,j]-totals[:,4,j]
    writer.writerow([panel,coverage[j].mean(),*totals[:,:,j].sum(0).mean(-1),method,d.sum(0).mean(),*np.quantile(w@d.sum(0),[.00625,.99375]),*d.mean(-1)])
if __name__=='__main__':main()
