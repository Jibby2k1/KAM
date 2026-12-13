from replay import *
import csv
def save(path,rows):
 with open(path+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
arms=['radial-C','dot-C','radial-L','dot-L']
def load():
 gate()
 data=[];fixed=[]
 for i in range(36):
  with read(Path('receipts')/name(i)) as d:
   x=np.stack([d[f'score{j}'] for j in steps])
   if 'count' in d:
    assert i==27
    count=d['count']
    assert count.shape==(1024,4) and np.isfinite(count).all() and (count[:,0]>=count[:,1]-1e-10).all()
   assert x.shape==(7,1024,16 if i//9%2 else 22) and np.isfinite(x).all()
   for k,j,h in [(0,1,8),(1,3,7),(7,14,15)]:np.testing.assert_allclose(x[...,k],x[...,j]+x[...,h],rtol=0,atol=1e-11)
   data.append(x[...,:16])
   if i//9%2==0:fixed.append(x[...,16:])
 v=np.stack(data).reshape(4,9,7,1024,16)
 np.testing.assert_array_equal(v[:2,:,0],v[2:,:,0])
 f=np.stack(fixed).reshape(2,9,7,1024,6)
 delta=v[1::2]-v[::2]
 for a,b in [(delta[...,1],f[...,0]+f[...,1]),(f[...,0],f[...,3:5].mean(-1)),(delta[...,15],f[...,1]-f[...,2])]:
  np.testing.assert_allclose(a,b,atol=1e-11,rtol=0)
 return v,f,count

def samples(diff,ix,N=200000):
 g=np.random.default_rng(49193)
 n=ix.max()+1
 counts=np.bincount(ix)
 assert len(ix)==1024 and n>=64 and counts.max()<=16 and counts.min()>0
 totals=np.stack([np.bincount(ix,s,minlength=n) for s in diff.reshape(-1,len(ix))]).reshape(8,9,n)
 sw=g.integers(9,size=(N,9))
 draws=np.empty((N,8))
 for h in range(0,N,1000):
  sl=slice(h,h+1000)
  size=len(sw[sl])
  def weights(x,k):return np.bincount((x+np.arange(size)[:,None]*k).ravel(),minlength=size*k).reshape(size,k)
  cw=weights(g.integers(n,size=(size,n)),n)
  draws[sl]=np.einsum('ns,ksm,nm->nk',weights(sw[sl],9),totals,cw,optimize=True)/(cw@counts)[:,None]/9
 loo=(totals.sum(2,keepdims=True)-totals).mean(1)/(len(ix)-counts)
 return (*np.quantile(draws,[.025/8,1-.025/8],axis=0),loo)

def main():
 v,f,count=load()
 ix=np.load('calls.npy').astype(int)
 scores=[];tests=[];pairs=[];seeds=[]
 labels='raw cal accuracy logrank mrr topchange rankchange slack offset rare rare_cal rare_rank common_cal common_rank competition tail'.split()
 for i,arm in enumerate(arms):
  for j,step in enumerate(steps):
   a=v[i,:,j].mean(1)
   for n,b in enumerate(a):seeds.append(dict(arm=arm,step=step,start=n+46101,**dict(zip(labels,b))))
   b=a.mean(0)
   scores.append(dict(arm=arm,step=step,ppl=np.exp(b[1]),raw_ppl=np.exp(b[0]),**dict(zip(labels,b))))
   if i%2==0:
    u=f[i//2,:,j].mean((0,1))
    pairs.append(dict(arm=arm[-1],step=step,**dict(zip('within outside movement dot_within radial_within overlap'.split(),u))))
 c=count.mean(0)
 save('reference',[dict(nll=c[0],ppl=np.exp(c[0]),logrank=c[1],accuracy=c[2],mrr=c[3])])
 save('scores',scores);save('paired',pairs);save('starts',seeds)
 contrasts=[(2,3),(0,1),(0,2),(1,3)]
 keys=[(a,b,k) for a,b in contrasts for k in (1,3)]
 diff=np.stack([v[a,:,-1,:,k]-v[b,:,-1,:,k] for a,b,k in keys])
 lo,hi,loo=samples(diff,ix)
 for i,(a,b,k) in enumerate(keys):
  u=diff[i].mean(1)
  verdict='win' if hi[i]<0 and (u<0).sum()>=8 and loo[i].max()<0 else 'loss' if lo[i]>0 and (u>0).sum()>=8 and loo[i].min()>0 else 'unresolved'
  tests.append(dict(first=arms[a],second=arms[b],metric=labels[k],estimate=u.mean(),lo=lo[i],hi=hi[i],wins=sum(u<0),loo_min=loo[i].min(),loo_max=loo[i].max(),decision=verdict))
 save('tests',tests)
if __name__=='__main__':main()
