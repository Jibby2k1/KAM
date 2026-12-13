import numpy as np,csv,hashlib
from pathlib import Path
steps=[0,32,128,512,1024,1536,2048]
fields='raw cal acc logrank mrr topchange rankchange slack offset rare rare_cal rare_logrank common_cal common_logrank'.split()
names=[a+'-'+t for a in ['dot','radial'] for t in 'LCUP']
pairs=[('radial-'+t,'dot-'+t) for t in 'LCUP']+[(a+'-'+x,a+'-'+y) for a in ['dot','radial'] for x,y in ['CL','UL','UC','PC']]
def write(name,rows):
 with open(name+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(root,n):
 p=root/'receipts'/n
 digest,file=Path(str(p)+'.sha256').read_text().split()
 assert file==n and hashlib.sha256(p.read_bytes()).hexdigest()==digest
 return np.load(p)
def read(name,s):
 arch,arm=name.split('-');n=f'{arch}-{s}-{arm}.npz'
 ref=Path('../xpiecerank-v1' if arm in 'LC' else '../xpiecerankcontrols-v1')
 with load(Path('.'),n) as d, load(ref,n) as prev,load(Path('../xpiecemarginal-v1'),n) as original:
  for k in ['init','head','trace','rows']:
   np.testing.assert_array_equal(d[k],original[k])
   np.testing.assert_array_equal(d[k],prev[k])
  for j in steps:np.testing.assert_array_equal(d[f'dev{j}'],prev[f'dev{j}'])
  z=np.stack([d[f'score{j}'] for j in steps])
  assert z.shape==(7,880,14) and np.isfinite(z).all() and z[...,7].min()>=0
  for col,a,b in [(1,10,12),(3,11,13),(1,3,7),(0,1,8)]:
   np.testing.assert_allclose(z[...,col],z[...,a]+z[...,b],atol=1e-12,rtol=0)
  return z
def main():
 book=np.load('openstax-book.npy');chapter=np.load('openstax-chapter.npy')
 assert len(set(chapter))==152 and np.array_equal(book,chapter//1000)
 fits=np.array([[read(n,s) for s in range(46101,46110)] for n in names])
 assert np.all(fits[...,9]==fits[0,0,0,:,9])
 for i in range(8):np.testing.assert_array_equal(fits[i,:,0],fits[(i//4)*4,:,0])
 print('All 72 traces and 504 checkpoints, temperatures, frequency contributions and paired initial scores checked.')
 grouped=np.array([fits[:,:,:,book==h].mean(3) for h in range(7)])
 rows=[];details=[]
 for h,n in enumerate(names):
  for j,step in enumerate(steps):
   v=grouped[:,h,:,j].mean(1)
   avg=v.mean(0)
   rows.append(dict(model=n,step=step,ppl=np.exp(avg[1]),**dict(zip(fields,avg))))
   for b,x in enumerate(v):details.append(dict(model=n,step=step,book=b,**dict(zip(fields,x))))
 write('trajectory',rows);write('by_book',details)
 tests=[];N=180000;rng=np.random.default_rng(49143)
 starts=rng.multinomial(9,[1/9]*9,N)
 keys=[(names.index(x),names.index(y),k) for x,y in pairs for k in (1,3)]
 diffs=np.stack([fits[x,:,-1,:,k]-fits[y,:,-1,:,k] for x,y,k in keys])
 draws=np.zeros((N,len(keys)))
 for b in range(7):
  ids=np.unique(chapter[book==b])
  sizes=np.array([sum(chapter==i) for i in ids])
  sums=np.stack([diffs[:,:,chapter==i].sum(2) for i in ids],axis=-1)
  w=rng.multinomial(len(ids),[1/len(ids)]*len(ids),N)
  for start in range(0,N,4096):
   ix=slice(start,start+4096)
   values=np.einsum('ns,ksb,nb->nk',starts[ix],sums,w[ix],optimize=True)/(w[ix]@sizes)[:,None]/9
   if start==0:
    for j in [0,17,191]:
     si=np.repeat(np.arange(9),starts[j])
     mi=np.concatenate([np.flatnonzero(chapter==h) for h in np.repeat(ids,w[j])])
     np.testing.assert_allclose(diffs[:,si][:,:,mi].mean((1,2)),values[j],atol=1e-12,rtol=0)
   draws[ix]+=values/7
 lo,hi=np.quantile(draws,[.025/24,1-.025/24],axis=0)
 for i,(x,y,k) in enumerate(keys):
  v=grouped[:,x,:,-1,k]-grouped[:,y,:,-1,k]
  seed=v.mean(0);books=v.mean(1)
  win=hi[i]<0 and sum(seed<0)>=8 and sum(books<0)>=6
  loss=lo[i]>0 and sum(seed>0)>=8 and sum(books>0)>=6
  tests.append(dict(first=names[x],second=names[y],metric=fields[k],estimate=v.mean(),lo=lo[i],hi=hi[i],wins=sum(seed<0),books=sum(books<0),decision='win' if win else 'loss' if loss else 'unresolved'))
  print(names[x],names[y],fields[k],*[round(z*1000,2) for z in [v.mean(),lo[i],hi[i]]],tests[-1]['decision'])
 write('tests',tests)
if __name__=='__main__':main()
