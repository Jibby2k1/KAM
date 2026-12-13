import csv,numpy as np
def save(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
sources=['wire','reviews','xsum','arxiv','c4','books','manuals','reports','external']
pairs=['HR','HA','HP','HD','XH','XR','AR','PR']
arms='BRAPHDX'
rng=np.random.default_rng(48641)
sample=lambda n:rng.multinomial(n,[1/n]*n,180000)/n
sw=sample(9)
bs=[sample(n) for n in (32,32,48,48,48,32,32,32,16)]
scores=[];tests=[];validation=[];selections=[]
for m in ('dot','radial'):
 fits=[]
 for seed in range(46101,46110):
  with np.load(f'receipts/{m}-{seed}-C.npz') as d:
   fits.append({k:d[k] for k in d if k.startswith('ctx')})
   for i,a in enumerate(arms):
    v=d['validation'][i]
    validation.append(dict(model=m,seed=seed,arm=a,news_loss=v[0],news_auc=v[1],med_loss=v[2],med_auc=v[3],intercept=d['biases'][i]))
   for a,q in zip('APHDX',d['selection'].reshape(5,3,-1)):
    for j,r in enumerate(q):
     selections.append(dict(model=m,seed=seed,arm=a,selected=bool(j==q[:,3].argmin()),**dict(zip(['ridge','grad_inf','fit_objective','validation_loss','norm','initial_intercept'],r))))
 for i,s in enumerate(sources):
  data=np.stack([d[f'ctx{i}'] for d in fits])
  denom=data[0,:,0,1]*np.log(2)
  for a,row in zip(arms,data.sum(1).mean(0)):
   n,b,l,c,r,rl,bl,wl,mass,brier,sat,z=row
   scores.append(dict(model=m,source=s,arm=a,targets=int(n),bytes=int(b),rare=int(r),nll=l/n,ppl=np.exp(l/n),bpb=l/denom.sum(),rare_bpb=rl/denom.sum(),common_bpb=(l-rl)/denom.sum(),event_nll=bl/n,within_nll=wl/n,top1=c/n,predicted_mass=mass/n,brier=brier/n,saturation=sat/n,shift=z/n))
  for a,b in pairs:
   delta=data[:,:,arms.index(b)]-data[:,:,arms.index(a)]
   x=delta[:,:,2];rd=delta[:,:,5]
   draws=np.einsum('ij,ij->i',sw,bs[i]@x.T)/(bs[i]@denom)
   lo,hi=np.quantile(draws,[.025/144,1-.025/144])
   wins=int((x.sum(1)>0).sum())
   tests.append(dict(model=m,source=s,first=a,second=b,estimate=x.mean()/denom.mean(),lo=lo,hi=hi,wins=wins,passed=bool(lo>0 and wins>=8),rare=rd.mean()/denom.mean(),common=(x-rd).mean()/denom.mean()))
for k in ('scores','tests','validation','selections'):save(k,globals()[k])
for a,b in pairs:
 t=[r for r in tests if r['first']==a and r['second']==b]
 print(a+b,sum(v['passed'] for v in t),sum(v['hi']<0 and v['wins']<=1 for v in t),np.round([v['estimate']*1000 for v in t],3))
for a in arms:
 print(a,np.mean([[r[k] for k in ['news_loss','news_auc','med_loss','med_auc','intercept']] for r in validation if r['arm']==a],0))
