import csv,numpy as np,hashlib,ast
from pathlib import Path
root=Path('receipts')
rank=Path('../xpiecerank-v1');books=Path('../xpiecerankfresh-v1')
steps=[0,32,128,512,1024,1536,2048]
metrics='raw cal acc logrank mrr topchange rankchange slack offset rare rare_cal rare_logrank common_cal common_logrank'.split()
names='CNABD'
def read(src,n):
 p=src/'receipts'/n
 assert hashlib.sha256(p.read_bytes()).hexdigest()==Path(str(p)+'.sha256').read_text().split()[0]
 return np.load(p)
def save(n,rows):
 with open(n+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def accounting():
 jobs={r[0]:r for r in [s.split('|') for s in (root/'base.accounting').read_text().splitlines()]}
 tasks=[]
 for s in (root/'base.jobs').read_text().splitlines():
  j,a,ix=s.split(' ',2);ids=ast.literal_eval(ix);tasks+=ids
  assert jobs[j][1:3]==['COMPLETED','0:0'] and 'gres/gpu:l4=1' in jobs[j][5]
  lines=[f'radial-{46101+i%9}-{names[i//9]}.npz complete' for i in ids]
  assert (root/f'slurm-{j}.out').read_text().strip().splitlines()==lines
 assert sorted(tasks)==list(range(36))
 print(len(jobs),'jobs',sum(int(v[4]) for v in jobs.values()),'L4 seconds')
def load(s):
 runs=[]
 for t in names[:-1]:
  with read(Path('.'),f'radial-{s}-{t}.npz') as d:
   v=np.stack([d[f'score{j}'] for j in steps])
   assert v.shape==(7,2776,14) and np.isfinite(v).all()
   for i,j,k in [(1,10,12),(3,11,13),(0,1,8),(1,3,7)]:
    np.testing.assert_allclose(v[...,i],v[...,j]+v[...,k],atol=1e-12,rtol=0)
   if t=='C':init=d['trace'][0]
   else:
    assert d['trace'][0]==init
    np.testing.assert_array_equal(v[0],runs[0][0])
    np.testing.assert_array_equal(v[:,:,9],runs[0][:,:,9])
   runs.append(v)
 for arch in ['radial','dot']:
  n=f'{arch}-{s}-C.npz'
  with read(rank,n) as txt,read(rank/'transfer',n) as sp,read(books,n) as bk:
   old=[]
   for j in steps:
    a=txt[f'score{j}'].reshape(-1,9);b=sp[f'score{j}'];c=bk[f'score{j}']
    old.append(np.concatenate([np.repeat(a,32,axis=0),b,c[:,:9]]))
   if arch=='radial':
    with read(Path('.'),n) as native:
     for k in ['trace','init','head','rows']:np.testing.assert_array_equal(native[k],txt[k])
     for j in steps:np.testing.assert_array_equal(native[f'dev{j}'],txt[f'dev{j}'])
    np.testing.assert_array_equal(runs[0][:,1280:,:9],np.stack(old)[:,1280:])
    np.testing.assert_allclose(runs[0][:,:1280,:9].reshape(7,40,32,9).mean(2),np.stack(old)[:,:1280:32],rtol=0,atol=1e-11)
   else:
    z=np.full_like(runs[0],np.nan);z[:,:,:9]=np.stack(old)
    for h,j in enumerate(steps):z[h,1896:]=bk[f'score{j}']
    runs.append(z)
 return np.stack(runs)
def main():
 accounting()
 data=np.stack([load(s) for s in range(46101,46110)],1)
 print('Replayed native training traces, per-panel scores, all initial matches and decomposition identities')
 groups=np.load(books/'openstax-book.npy');ch=np.load(books/'openstax-chapter.npy')
 ms=[np.load(rank/'intake'/(k+'-month.npy')) for k in ['denver','king','alameda']]
 N=180000;tests=[];scores=[];details=[]
 for index,panel in enumerate(['text','speech','books']):
  rng=np.random.default_rng(49171+index)
  draw=lambda n:rng.multinomial(n,[1/n]*n,N).astype(np.int16)
  sw=draw(9)
  if panel=='text':
   items=[data[:,:,:,i:i+256].reshape(5,9,7,8,32,14).mean(4) for i in range(0,1280,256)]
   labels=[np.arange(8)]*5
  if panel=='speech':
   items=np.split(data[:,:,:,1280:1896],[365,477],axis=3);grid=np.unique(np.concatenate(ms))
   labels=[np.searchsorted(grid,m) for m in ms];w=draw(len(grid))
   while True:
    bad=np.any(w@np.stack([np.bincount(u,minlength=len(grid)) for u in labels]).T==0,1)
    if not bad.any():break
    w[bad]=rng.multinomial(len(grid),[1/len(grid)]*len(grid),bad.sum())
  if panel=='books':
   items=[data[:,:,:,1896:][:,:,:,groups==i] for i in range(7)]
   labels=[np.unique(ch[groups==i],return_inverse=True)[1] for i in range(7)]
  avg=np.mean([v.mean(3) for v in items],axis=0)
  for i,t in enumerate(names):
   for j,step in enumerate(steps):
    vec=avg[i,:,j].mean(0)
    scores.append(dict(panel=panel,arm=t,step=step,ppl=np.exp(vec[1]),**{k:q if np.isfinite(q) else '' for k,q in zip(metrics,vec)}))
    for h,v in enumerate(items):
     row=v[i,:,j].mean((0,1))
     details.append(dict(panel=panel,arm=t,step=step,source=h,cal=row[1],logrank=row[3]))
  keys=[(names.index(i),names.index(j),k) for i,j in ['AB','CN','CA','CB','ND'] for k in [1,3]]
  draws=np.zeros((N,len(keys)))
  for v,ix in zip(items,labels):
   if panel!='speech':w=draw(ix.max()+1)
   dif=np.stack([v[i,:,-1,:,k]-v[j,:,-1,:,k] for i,j,k in keys])
   sums=np.stack([np.bincount(ix,u,minlength=w.shape[1]) for u in dif.reshape(-1,len(ix))]).reshape(len(keys),9,-1)
   den=w@np.bincount(ix,minlength=w.shape[1])
   for start in range(0,N,4000):
    q=slice(start,start+4000)
    val=np.einsum('ns,ksb,nb->nk',sw[q],sums,w[q],optimize=True)/den[q,None]/9
    if start==0:
     for h in (0,712,2915):
      si=np.repeat(np.arange(9),sw[h]);wi=np.repeat(np.arange(len(ix)),w[h,ix])
      np.testing.assert_allclose(dif[:,si][:,:,wi].mean((1,2)),val[h],atol=1e-11)
    draws[q]+=val/len(items)
  lo,hi=np.quantile(draws,[.025/30,1-.025/30],axis=0)
  for n,(i,j,k) in enumerate(keys):
   u=avg[i,:,-1,k]-avg[j,:,-1,k]
   status='win' if hi[n]<0 and sum(u<0)>=8 else 'loss' if lo[n]>0 and sum(u>0)>=8 else 'unresolved'
   tests.append(dict(panel=panel,first=names[i],second=names[j],metric=metrics[k],estimate=u.mean(),lo=lo[n],hi=hi[n],wins=sum(u<0),decision=status))
   print(panel,names[i],names[j],metrics[k],*[round(x*1000,3) for x in (u.mean(),lo[n],hi[n])],status)
 save('tests',tests);save('scores',scores);save('sources',details)
if __name__=='__main__':main()
