import sys
sys.path.insert(0,'../xpiecebit-v1')
from bit import data,V
import numpy as np,csv
def get(k,obs,vals):
 i=obs.searchsorted(k)
 ix=np.minimum(i,len(obs)-1)
 return vals[ix]*(obs[ix]==k)
def main():
 f,(a,b,y),(l,r,t)=data()
 pair=a+V*b; query=l+V*r
 pq,ct=np.unique(pair*V+y,return_counts=True)
 pairs,num=np.unique(pq//V,return_counts=True)
 support=get(query,pairs,num)
 n=get(query,pairs,np.add.reduceat(ct,np.r_[0,num.cumsum()[:-1]]))
 hits=get(query*V+t,pq,ct)
 def wb(count,N,T,q):
  return (count+np.where(N,T,1)*q)/np.where(N,N+T,1)
 def more(v):
  return wb(hits,n,support,v)
 u=(np.bincount(y,minlength=V)[t]+.5)/(len(y)+V/2)
 def stats(level,q):
  codes=level*V+pq%V
  types,inv,mult=np.unique(codes,return_inverse=True,return_counts=True)
  freq=np.bincount(inv,weights=ct)
  sizes=np.bincount(types//V,minlength=2*V)[q]
  counts=np.bincount(level,weights=ct,minlength=2*V)[q]
  times=get(q*V+t,types,freq)
  rare=mult[inv]==1
  drop=get(query,pairs,np.add.reduceat(rare.astype(int),np.r_[0,num.cumsum()[:-1]]))
  assert (sizes>=drop).all() and (counts>=n).all() and (times>=hits).all()
  return (times,counts,sizes),(times-hits,counts-n,sizes-drop)
 def code(k):
  return k//V+V*(f[k//V,0]&f[k%V,1])
 direct,less=stats(pq//(V*V),r)
 bit,sub=stats(code(pq//V),code(query))
 C=wb(*direct,u);B=wb(*bit,C)
 P=more(C);H=more(B);D=more(wb(*direct,C))
 Hm=more(wb(*sub,C));Dm=more(wb(*less,C))
 for before,after in [(H,Hm),(D,Dm)]:np.testing.assert_array_equal(before[n==0],after[n==0])
 miss=bit[0]==0
 assert np.all(H[miss]<=P[miss]) and np.all(Hm[miss]<=P[miss])
 # Full distributions from independent row filtering.
 prior=(np.bincount(y,minlength=V)+.5)/(len(y)+V/2)
 for j in np.r_[np.arange(0,len(t),31909),np.flatnonzero(n==0)[:2]]:
  ix=b==r[j]; v=a[ix]==l[j];w=(f[b[ix],0]&f[a[ix],1])==(f[r[j],0]&f[l[j],1])
  def full(mask,parent):
   freq=np.bincount(y[ix][mask],minlength=V);T=np.count_nonzero(freq)
   return (freq+T*parent)/(freq.sum()+T) if T else parent
  c=full(np.ones_like(v),prior)
  for back,pred in zip([c,full(w,c),full(~v&w,c),full(np.ones_like(v),c),full(~v,c)],[P,H,Hm,D,Dm]):
   prob=full(v,back);assert abs(prob.sum()-1)<1e-12 and abs(prob[t[j]]-pred[j])<1e-12
 L=-np.log(np.stack([C,B,P,H,Hm,D,Dm]))
 old=list(csv.DictReader(open('../xpiecebit-v1/results.csv')))
 rng=np.random.default_rng(45073);weights=rng.multinomial(64,[1/64]*64,size=50000)/64
 blk=L.reshape(7,2,64,-1).mean(-1)
 np.savez_compressed('blocks.npz',loss=blk)
 with open('results.csv','w') as g,open('contributions.csv','w') as out:
  z=csv.writer(g);z.writerow('panel P H reduced_H D reduced_D comparison mean lo hi'.split())
  s=csv.writer(out);s.writerow('panel group fraction H_cost reduced_H_cost D_cost reduced_D_cost'.split())
  for i,src in enumerate(['XSum','arXiv']):
   c,b0,p,h,hm,d,dm=blk[:,i]
   for u,v in zip('CBPH',[c,b0,p,h]):assert abs(float(old[2*i][u])-v.mean())<1e-12
   for label,x in [('removal',h-hm),('net',p-hm),('interaction',h-hm-d+dm)]:
    z.writerow([src,*blk[2:,i].mean(-1),label,x.mean(),*np.quantile(weights@x,[.025/6,1-.025/6])])
   for name,m in [('seen pair continuation',hits>0),('bit only',(hits==0)&~miss),('unseen bit continuation',miss)]:
    s.writerow([src,name,m.reshape(2,-1)[i].mean(),*((L[3:]-L[2])*m).reshape(4,2,-1)[:,i].mean(-1)])
 print('independent reconstruction, normalization, unseen equality, pointwise sign passed')
if __name__=='__main__':main()
