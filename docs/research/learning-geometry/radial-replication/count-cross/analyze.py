import csv,numpy as np
def save(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
sources=['wire','reviews','xsum','arxiv','c4']
rng=np.random.default_rng(48601)
sample=lambda n:rng.multinomial(n,[1/n]*n,100000)/n
sw=sample(9)
bs={s:sample(32 if j<2 else 48) for j,s in enumerate(sources)}
scores=[];tests=[];cells=[];shift=[]
for m in ['dot','radial']:
 z={a:[dict(np.load(f'receipts/{m}-{i}-{a}.npz')) for i in range(46101,46110)] for a in 'LF'}
 def get(a,k):return np.stack([r[k] for r in z[a]])
 for j,s in enumerate(sources):
  tag=dict(model=m,source=s)
  v,f=[get(a,'panel'+str(j)) for a in 'LF']
  u,y=[get(a,'cross'+str(j)) for a in 'LF']
  a,b,c,d=v[:,:,4],u[:,:,0],u[:,:,1],v[:,:,6]
  smooth=((a-b)+(c-d))/2
  weight=((a-c)+(b-d))/2
  np.testing.assert_allclose(smooth+weight,a-d,atol=1e-14)
  metrics=dict(Smooth=smooth,Weight=weight,SmoothFirst=a-b,WeightFirst=a-c,FullOriginal=y[:,:,2]-a,FullDouble=y[:,:,3]-d,FullRefit=f[:,:,6]-d,Neural=v[:,:,2]-d)
  for k,x in metrics.items():
   lo,hi=np.quantile(((sw@x)*bs[s]).sum(1),[.025/80,1-.025/80])
   wins=int((x.mean(1)>0).sum())
   tests.append(dict(**tag,test=k,saving=x.mean(),lo=lo,hi=hi,wins=wins,passed=bool(lo>0 and wins>=8)))
  for k,x in dict(original=a,smooth_only=b,weight_only=c,both=d,counts=v[:,:,2],half_double=u[:,:,4],local_fixed=y[:,:,3],local_refit=f[:,:,6],local_half_double=y[:,:,4]).items():
   scores.append(dict(**tag,arm=k,nll=x.mean(),ppl=np.exp(x.mean())))
  print(m,s,*[f'{k} {x.mean()*1000:.2f}' for k,x in metrics.items()])
 for arm in 'LF':
  A,B=[get(arm,'bins'+str(i)) for i in range(2)]
  np.testing.assert_array_equal(A[:,:,0],np.tile(A[0,:,0],(9,1)))
  mass=np.minimum(A[0,:,0],B[0,:,0]);overlap=mass.sum()/153600
  for X,s in zip([A,B],sources):
   X=X.mean(0)
   assert X[:,0].sum()==153600
   rate=X[:,1:]/np.maximum(X[:,:1],1)
   for i,row in enumerate(rate):
    if X[i,0]>0:cells.append(dict(model=m,source=s,arm=arm,entropy_lower=(i//6)/2,support_lower=[0,1,2,8,32,128][i%6],count=X[i,0],matched=mass[i],slope=row[0],share=row[1],gate_cost=row[2]))
   for kind,h in [('original',X[:,0]),('matched',mass)]:
    r=np.average(rate,weights=h,axis=0)
    shift.append(dict(model=m,source=s,arm=arm,distribution=kind,coverage=h.sum()/153600,slope=r[0],share=r[1],gate_cost=r[2],entropy=r[3],log_support=r[4]))
for k in ['tests','scores','cells','shift']:save(k,globals()[k])
for k in metrics:print(k,sum(r['passed'] for r in tests if r['test']==k))
