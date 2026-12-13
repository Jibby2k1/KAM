import csv,numpy as np
def save(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
sources=['wire','reviews','xsum','arxiv','c4']
strata=['all','zero','1-9','10-99','100-999','1000+','at','newline','single','pooled','rare','common']
cols='nll binloss withinbin binary within top1 rms centered gap mass'.split()
rng=np.random.default_rng(48614)
sample=lambda n:rng.multinomial(n,[1/n]*n,240000)/n
sw=sample(9)
bs={s:sample(32 if j<2 else 48) for j,s in enumerate(sources)}
scores=[];tests=[];gaps=[];offsets=[]
for m in ['dot','radial']:
 data={a:[dict(np.load(f'receipts/{m}-{i}-{a}.npz')) for i in range(46101,46110)] for a in 'LCU'}
 for step in [1024,2048]:
  for a,q in data.items():
   diag=np.stack([v[f'bias{step}'] for v in q])
   for seed,(bias,p,before,after) in enumerate(diag,46101):
    offsets.append(dict(model=m,step=step,arm=a,seed=seed,bias=bias,dev_share=p,before=before,after=after))
  for i,s in enumerate(sources):
   raw={a:np.stack([v[f'freq{step}_{i}'] for v in q]) for a,q in data.items()}
   for k,mode in enumerate(('raw','cal','bias')):
    tag=dict(model=m,source=s,step=step,mode=mode)
    for a,x in raw.items():
     sums=x[:,:,k].sum(1).mean(0)
     for name,row in zip(strata,[*sums,sums[0]-sums[-1]]):
      n=int(row[0])
      if n:scores.append(dict(**tag,arm=a,stratum=name,targets=n,ppl=np.exp(row[1]/n),**dict(zip(cols,row[1:]/n))))
    for a,b in ('CU','LU','LC'):
     d=(raw[a][:,:,k]-raw[b][:,:,k])/4800
     h=d.mean((0,1))
     r=h[-1,1];all_=h[0,1];c=all_-r
     p=raw[a][:,:,k,-1,0].mean()/4800
     gaps.append(dict(**tag,first=a,second=b,total=all_,rare=r,common=c,binary=h[0,4],within=h[0,5],binloss=h[0,2],withinbin=h[0,3],standardized=.01*r/p+.99*c/(1-p) if p else '',**dict(zip(strata[1:-2],h[1:-1,1]))))
     if a+b=='CU' and step==2048 and mode=='cal':
      total=d[:,:,0,1];rare=d[:,:,-1,1]
      for contrast,x in [('total',total),('majority',rare-.5*total),('common',total-rare)]:
       draws=np.einsum('ij,ij->i',sw,bs[s]@x.T)
       lo,hi=np.quantile(draws,[.025/30,1-.025/30])
       wins=int((x.mean(1)>0).sum())
       tests.append(dict(model=m,source=s,contrast=contrast,estimate=x.mean(),lo=lo,hi=hi,wins=wins,passed=bool(lo>0 and wins>=8)))
assert len(tests)==30
for name in ('scores','gaps','tests','offsets'):save(name,globals()[name])
for v in gaps:
 if v['step']==2048 and v['first']=='C':
  print(v['model'],v['source'],v['mode'],*[round(v[k]*1000,2) for k in ['total','rare','common','binary','within','at','newline']])
