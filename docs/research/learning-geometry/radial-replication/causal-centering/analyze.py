import csv,numpy as np
def save(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
sources=['wire','reviews','xsum','arxiv','c4','books','manuals','reports','external']
arms='AHCLO'
rng=np.random.default_rng(48652)
sample=lambda n:rng.multinomial(n,[1/n]*n,180000)/n
sw=sample(9)
bs=[sample(n) for n in (32,32,48,48,48,32,32,32,16)]
scores=[];tests=[];parts=[]
for m in ('dot','radial'):
 fits=[]
 for seed in range(46101,46110):
  with np.load(f'receipts/{m}-{seed}-C.npz') as d:fits.append([d[f'seq{i}'] for i in range(9)])
 for i,s in enumerate(sources):
  data=np.stack([d[i] for d in fits])
  denom=data[0,:,0,1]*np.log(2)
  for j,a in enumerate(arms):
   x=data[:,:,j];tot=x.sum(1)
   n,b,l,c,r,rl,bl,wl,mass,brier,v,align,kl,doc,en,err,w=tot.mean(0)
   scores.append(dict(model=m,source=s,arm=a,targets=int(n),bytes=int(b),rare=int(r),nll=l/n,ppl=np.exp(l/n),bpb=l/denom.sum(),rare_bpb=rl/denom.sum(),common_bpb=(l-rl)/denom.sum(),event_nll=bl/n,within_nll=wl/n,top1=c/n,predicted_mass=mass/n,brier=brier/n,mean_shift=v/n,energy=en/n,weighted_energy=w/n))
   overall=(tot[:,10]*tot[:,15]/tot[:,0]).mean()
   block=(x[:,:,10]*x[:,:,15]/x[:,:,0]).sum(1).mean()
   components=np.array([overall,block-overall,doc-block,align-doc,kl,align-doc-kl,align-kl])/denom.sum()
   np.testing.assert_allclose(components[:4].sum()-components[4],(data[:,:,0,2]-x[:,:,2]).sum(1).mean()/denom.sum(),atol=1e-12)
   parts.append(dict(model=m,source=s,arm=a,**dict(zip(['mean','between_blocks','between_docs','within_docs','kl','within_net','saving'],components))))
  for code in ['CA','CH','CL','Cnet','Hnet']:
   x=data[:,:,arms.index(code[0])]
   if code.endswith('net'):diff=x[:,:,11]-x[:,:,13]-x[:,:,12]
   else:diff=data[:,:,arms.index(code[1]),2]-x[:,:,2]
   draws=np.einsum('ij,ij->i',sw,bs[i]@diff.T)/(bs[i]@denom)
   lo,hi=np.quantile(draws,[.025/90,1-.025/90])
   wins=int((diff.sum(1)>0).sum())
   tests.append(dict(model=m,source=s,contrast=code,estimate=diff.mean()/denom.mean(),lo=lo,hi=hi,wins=wins,passed=bool(lo>0 and wins>=8)))
for k in ('scores','tests','parts'):save(k,globals()[k])
for a in ['CA','CH','CL','Cnet','Hnet']:
 t=[r for r in tests if r['contrast']==a]
 print(a,sum(v['passed'] for v in t),sum(v['hi']<0 and v['wins']<=1 for v in t),np.round([v['estimate']*1000 for v in t],3))
