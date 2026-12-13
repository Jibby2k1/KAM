from pathlib import Path
import numpy as np,csv,hashlib
text='wire reviews xsum arxiv c4'.split()
speech='denver king alameda'.split()
books=Path('../xpiecerankfresh-v1')
rank=Path('../xpiecerank-v1')
arms=['native','aligned','rotated','first','second']
archs=['dot','radial']
def save(n,rows):
 with open(n+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(src,n):
 p=src/'receipts'/n
 assert hashlib.sha256(p.read_bytes()).hexdigest()==Path(str(p)+'.sha256').read_text().split()[0]
 return np.load(p)
def load(arch,seed):
 n=f'{arch}-{seed}-C.npz'
 with read(Path('.'),n) as d,read(rank,n) as ref,read(rank/'transfer',n) as sp,read(books,n) as bk:
  for r in [ref,sp,bk]:
   np.testing.assert_array_equal(r['trace'],d['trace'])
   assert d['beta']==r['dev2048'][0]
  for j in [0,1]:
   sv=d['sv'+str(j)]
   assert sv.shape==(3,65) and np.all(sv[:,-1]>sv[:,0]*1e-10)
  bag={}
  for k in text+speech+['openstax']:
   a=d[k];u=d[k+'_stats']
   assert np.isfinite(a).all() and np.isfinite(u).all() and np.all(u[:,0,:,:,0]==0)
   assert a.shape==(len(a),5,3) and u.shape==(len(a),5,2,3,4)
   bag[k]=np.concatenate([a,u[...,0].mean((2,3))[...,None],u[...,2].mean((2,3))[...,None]],2)
  for a,b in [(np.stack([d[k][:,0].reshape(8,32,3).mean(1) for k in text]),ref),(np.concatenate([d[k][:,0] for k in speech]),sp),(d['openstax'][:,0],bk)]:
   np.testing.assert_allclose(a,b['score2048'][...,[1,3,2]],rtol=0,atol=1e-10)
  return bag
def main():
 fits=[[load(arch,s) for s in range(46101,46110)] for arch in archs]
 print('18 training traces and all native loss, rank and top-one values replayed')
 values={k:np.array([[t[k] for t in f] for f in fits]) for k in fits[0][0]}
 groups=np.load(books/'openstax-book.npy');ch=np.load(books/'openstax-chapter.npy')
 ms=[np.load(rank/'intake'/(k+'-month.npy')) for k in speech]
 N=180000;tests=[];scores=[]
 for index,panel in enumerate(['text','speech','books']):
  rng=np.random.default_rng(49151+index)
  draw=lambda n:rng.multinomial(n,[1/n]*n,N).astype(np.int16)
  sw=draw(9)
  if panel=='text':
   items=[values[k].reshape(2,9,8,32,5,5).mean(3) for k in text]
   labels=[np.arange(8)]*5
  if panel=='speech':
   items=[values[k] for k in speech];grid=np.unique(np.concatenate(ms))
   labels=[np.searchsorted(grid,m) for m in ms]
   w=draw(len(grid))
   while True:
    bad=np.any(w@np.stack([np.bincount(u,minlength=len(grid)) for u in labels]).T==0,1)
    if not bad.any():break
    w[bad]=rng.multinomial(len(grid),[1/len(grid)]*len(grid),bad.sum())
  if panel=='books':
   items=[values['openstax'][:,:,groups==i] for i in range(7)]
   labels=[np.unique(ch[groups==i],return_inverse=True)[1] for i in range(7)]
  avg=np.mean([v.mean(2) for v in items],axis=0)
  for i,arch in enumerate(archs):
   for j,mode in enumerate(arms):
    vec=avg[i,:,j].mean(0)
    scores.append(dict(panel=panel,arch=arch,arm=mode,cal=vec[0],rank=vec[1],acc=vec[2],localKL=vec[3],rms=np.sqrt(vec[4])))
  keys=[(i,j,k) for i in range(2) for j in [0,2] for k in [0,1]]
  draws=np.zeros((N,8))
  for v,ix in zip(items,labels):
   if panel!='speech':w=draw(ix.max()+1)
   dif=np.stack([v[i,:,:,1,k]-v[i,:,:,j,k] for i,j,k in keys])
   sums=np.stack([np.bincount(ix,u,minlength=w.shape[1]) for u in dif.reshape(-1,len(ix))]).reshape(8,9,-1)
   den=w@np.bincount(ix,minlength=w.shape[1])
   for start in range(0,N,4000):
    q=slice(start,start+4000)
    val=np.einsum('ns,ksb,nb->nk',sw[q],sums,w[q],optimize=True)/den[q,None]/9
    if start==0:
     for h in (0,712,2915):
      si=np.repeat(np.arange(9),sw[h]);wi=np.repeat(np.arange(len(ix)),w[h,ix])
      np.testing.assert_allclose(dif[:,si][:,:,wi].mean((1,2)),val[h],atol=1e-11)
    draws[q]+=val/len(items)
  lo,hi=np.quantile(draws,[.025/24,1-.025/24],axis=0)
  for n,(i,j,k) in enumerate(keys):
   u=avg[i,:,1,k]-avg[i,:,j,k]
   passes=(lo[n]>0 and sum(u>0)>=8) if i else (hi[n]<0 and sum(u<0)>=8)
   tests.append(dict(panel=panel,arch=archs[i],reference=arms[j],metric=['cal','logrank'][k],estimate=u.mean(),lo=lo[n],hi=hi[n],positive=sum(u>0),passes=passes))
   print(panel,archs[i],arms[j],['cal','logrank'][k],*[round(x*1000,3) for x in (u.mean(),lo[n],hi[n])],passes)
 save('tests',tests);save('scores',scores)
if __name__=='__main__':main()
