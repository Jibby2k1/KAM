import csv,numpy as np
from pathlib import Path
checks=[0,32,128,512,1024,1536,2048]
sources='wire reviews xsum arxiv c4'.split()
models=['dot','radial']
methods=sources+['sham_'+s for s in sources]+['pooled','balanced']
def save(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
if __name__=='__main__':
 rng=np.random.default_rng(49113)
 def draw(n):return rng.multinomial(n,[1/n]*n,180000)/n
 sw=draw(9);bs=[draw(8) for s in sources]
 tests=[];maps=[];base=[];summary=[]
 for model in models:
  data=[]
  for seed in range(46101,46110):
   with np.load(f'receipts/{model}-{seed}-C.npz') as f:data.append({k:f[k] for k in f.files if k.startswith(('map','base','norm'))})
  for step in checks:
   get=lambda key:np.stack([v[key+str(step)] for v in data])
   a=get('map')*1000
   nf=get('base')
   np.testing.assert_allclose(get('norm'),.01,atol=1e-10,rtol=0)
   assert a.shape==(9,5,2,12,8,5) and np.isfinite(a).all()
   np.testing.assert_allclose(a[...,2],a[...,3]+a[...,4],atol=1e-9)
   if not step:np.testing.assert_allclose(a[:,:,0],a[:,:,1],atol=1e-9,rtol=0)
   for i,s in enumerate(sources):
    ids=dict(model=model,source=s,step=step)
    nll,event,rare=nf[:,i].mean((0,1))
    base.append(dict(**ids,nll=nll,ppl=np.exp(nll),event_nll=event,conditional_nll=nll-event,rare=int(round(2048*rare))))
    for j,scaling in enumerate(['raw','adam']):
     for k,method in enumerate(methods):
      v=a[:,i,j,k].mean(1)
      plus,minus,linear,group,inside=v.mean(0)
      maps.append(dict(**ids,scaling=scaling,donor=method,saving=plus,reverse=minus,linear=linear,group=group,within=inside,kl=linear-plus,central_error=(plus-minus)/2-linear,positive=int((v[:,0]>0).sum())))
   for j,scaling in enumerate(['raw','adam']):
    v=a[:,:,j].mean((0,3));eye=np.eye(5,dtype=bool)
    mat=v[:,:5,0];sham=v[:,5:10,0]
    row=dict(model=model,step=step,scaling=scaling,same=mat[eye].mean(),other=mat[~eye].mean(),sham_same=sham[eye].mean(),sham_other=sham[~eye].mean(),pooled=v[:,10,0].mean(),balanced=v[:,11,0].mean(),cross_positive=int((mat[~eye]>0).sum()),same_group=v[:,:5,3][eye].mean(),other_group=v[:,:5,3][~eye].mean())
    summary.append(row)
    if j==0:print(model,step,'raw',*(round(row[q],4) for q in ['same','other','sham_same','sham_other','pooled','balanced']),row['cross_positive'])
  for i,s in enumerate(sources):
   p,b=a[:,i,0,10,:,0],a[:,i,0,11,:,0]
   q,c=a[:,i,1,10,:,0],a[:,i,1,11,:,0]
   for key,diff in [('balanced_raw',b-p),('balanced_adam',c-q),('adam_pooled',q-p),('adam_balanced',c-b),('pooled_raw',p)]:
    vals=np.einsum('ij,ij->i',sw,bs[i]@diff.T)
    lo,hi=np.quantile(vals,[.025/50,1-.025/50])
    tests.append(dict(model=model,source=s,contrast=key,estimate=diff.mean(),lo=lo,hi=hi,wins=int(sum(diff.mean(1)>0)),losses=int(sum(diff.mean(1)<0))))
 save('tests',tests);save('effects',maps);save('baseline',base);save('summary',summary)
 for m in models:
  for c in dict.fromkeys(r['contrast'] for r in tests):
   rows=[r for r in tests if r['model']==m and r['contrast']==c]
   print(m,c,''.join('+' if r['lo']>0 and r['wins']>=8 else '-' if r['hi']<0 and r['losses']>=8 else '?' for r in rows))
