import sys
sys.path.insert(0,'../xpiecebit-v1')
from bit import data,V,wb
import numpy as np,csv
def smooth(counts,parent):
 T=(counts>0).sum(-1,keepdims=True).clip(min=1)
 return (counts+T*parent)/(counts.sum(-1,keepdims=True)+T)
def main():
 f,(a,b,y),(l,r,t)=data()
 def flag(p,c):return f[p,1]&f[c,0]
 counts=np.bincount((b*2+flag(a,b))*V+y,minlength=V*V*2).reshape(V,2,V)
 allc=counts.sum(1)
 U=(allc.sum(0)+.5)/(y.size+V/2)
 C=smooth(allc,U)
 D=smooth(allc,C)
 q=flag(l,r).astype(int)
 base,alpha=wb(b*V+a,y,r*V+l,t)
 P=base+alpha*C[r,t]
 hit=counts[r,q,t]>0
 raw=P.copy(); real=P.copy();ctrl=P.copy()
 for k in [0,1]:
  bit=counts[:,k];S=bit>0
  B=smooth(bit,C)
  raw[q==k]=(base+alpha*B[r,t])[q==k]
  for X,out in [(B,real),(D,ctrl)]:
   z=(S*X).sum(1);z0=(S*C).sum(1)
   Y=np.where(S,X*(z0/np.where(z==0,1,z))[:,None],C)
   assert (Y>0).all()
   np.testing.assert_allclose(Y.sum(1),1,atol=1e-12,rtol=0)
   np.testing.assert_array_equal(Y[~S],C[~S])
   out[q==k]=(base+alpha*Y[r,t])[q==k]
   np.testing.assert_array_equal(out[~hit],P[~hit])
   # pair distribution is a convex combination of Y and the empirical pair law
 assert (base[~hit]==0).all()
 probs=np.stack([P,raw,real,ctrl])
 losses=-np.log(probs)
 blocks=losses.reshape(4,2,64,-1).mean(-1)
 np.savez_compressed('blocks.npz',loss=blocks)
 prior=list(csv.DictReader(open('../xpiecebackoff-v1/results.csv')))
 rng=np.random.default_rng(45074)
 w=rng.multinomial(64,np.full(64,1/64),size=50000)/64
 with open('scores.csv','w') as out,open('parts.csv','w') as g:
  z=csv.writer(out);s=csv.writer(g)
  z.writerow('panel baseline unrestricted protected control comparison saving lo hi slope'.split())
  s.writerow('panel model supported_cost unsupported_cost'.split())
  for j,label in enumerate(['XSum','arXiv']):
   np.testing.assert_allclose(blocks[:2,j].mean(-1),[float(prior[j*3][k]) for k in ['P','H']],rtol=0,atol=1e-12)
   for i,name in [(0,'base'),(3,'control')]:
    d=blocks[i,j]-blocks[2,j]
    slope=(1-real/probs[i]).reshape(2,-1)[j].mean()
    z.writerow([label,*blocks[:,j].mean(-1),name,d.mean(),*np.quantile(w@d,[.00625,.99375]),slope])
   for i,name in enumerate(['unmodified','unrestricted','protected','control']):
    y0=losses[i]-losses[0]
    s.writerow([label,name,*[(y0*m).reshape(2,-1)[j].mean() for m in [hit,~hit]]])
 print('Replayed original estimates. All 4092 distributions per correction normalized. Exact complement equality on every entry and scored target.')
if __name__=='__main__':main()
