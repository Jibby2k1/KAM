import csv,numpy as np
def save(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
sources=('books','manuals','reports')
rng=np.random.default_rng(48618)
sample=lambda n:rng.multinomial(n,[1/n]*n,120000)/n
sw=sample(9);bs={s:sample(32) for s in sources}
scores=[];tests=[];pairs=[];offsets=[]
for m in ['dot','radial']:
 data={}
 for arm in 'LCU':
  fits=[]
  for seed in range(46101,46110):
   with np.load(f'receipts/{m}-{seed}-{arm}.npz') as v:
    fits.append(v['result'])
    for adj,(x,f,b,a) in zip('RSF',v['offsets']):
     offsets.append(dict(model=m,arm=arm,seed=seed,adjustment=adj,coefficient=x,empirical=f,before=b,after=a))
  data[arm]=np.stack(fits)
 for i,s in enumerate(sources):
  by={}
  for arm,d in data.items():
   for k,view in enumerate(['native','normalized']):
    for j,scope in enumerate(['prefix','full']):
     for h,adj in enumerate('BRSF'):
      a=d[:,i,k,j,:,h]
      n,b,l,acc,r,rl,nl,nll,event,cond=a.sum(1).mean(0)
      scores.append(dict(model=m,source=s,view=view,scope=scope,arm=arm,adjustment=adj,targets=int(n),bytes=int(b),nll=l/n,ppl=np.exp(l/n),bpb=l/b/np.log(2),top1=acc/n,rare=int(r),rare_bpb=rl/b/np.log(2),newlines=int(nl),newline_bpb=nll/b/np.log(2),group_bpb=event/b/np.log(2),within_bpb=cond/b/np.log(2)))
      if j:by[arm+adj,k]=a[:,:,2]
  counts=data['C'][0,i,:,1,:,0,1]
  native=counts[0]
  gain=[by['CB',k]-by['CR',k] for k in range(2)]
  point=lambda x,k=0:x.mean()/counts[k].mean()/np.log(2)
  pairs.append(dict(model=m,source=s,native=point(gain[0]),normalized_on_native=point(gain[1]),normalized=point(gain[1],1),interaction=point(gain[0]-gain[1])))
  for c in ['CB','CS','CF','LR','UR']+(['interaction'] if i else []):
   diff=gain[0]-gain[1] if c=='interaction' else by[c,0]-by['CR',0]
   draws=((sw@diff)*bs[s]).sum(1)/(bs[s]@native)/np.log(2)
   lo,hi=np.quantile(draws,[.025/34,1-.025/34])
   wins=int((diff.sum(1)>0).sum())
   tests.append(dict(model=m,source=s,control=c,estimate=point(diff),lo=lo,hi=hi,wins=wins,passed=bool(lo>0 and wins>=8)))
assert len(tests)==34
for name,v in zip(('scores','tests','format','offsets'),(scores,tests,pairs,offsets)):save(name,v)
for x in pairs:print(x)
for c in ['CB','CS','CF','LR','UR','interaction']:
 r=[x for x in tests if x['control']==c]
 print(c,sum(x['passed'] for x in r),sum(x['hi']<0 and x['wins']<=1 for x in r),np.round([x['estimate'] for x in r],5))
