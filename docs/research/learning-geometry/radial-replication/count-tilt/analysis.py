from pathlib import Path
import csv,numpy as np
def write(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
models=['dot','radial'];sources=['XSum','arXiv','C4']
rng=np.random.default_rng(48541)
sw=rng.multinomial(9,np.ones(9)/9,100000)/9
bs={s:rng.multinomial(48,np.ones(48)/48,100000)/48 for s in sources}
scores=[];tests=[];geometry=[];weights=[];curves=[]
for m in models:
 fits={a:[dict(np.load(f'receipts/{m}-{i}-{a}.npz')) for i in range(46101,46110)] for a in 'LRZVF'}
 def get(a,k):return np.stack([f[k] for f in fits[a]])
 for a in 'LF':
  b=get(a,'coef').mean(0)
  weights.append(dict(model=m,arm=a,static=b[0],alternate=b[1],bias=b[10],count_entropy=b[11],decoder_entropy=b[12],TV=b[13],support=b[14]))
 for a in 'RZ':
  for j in [0,128,512,1024,2048]:
   n,u,k,h=get(a,'curve'+str(j)).mean(0)
   curves.append(dict(model=m,arm=a,step=j,dev_news_loss=n,lift=u,cost=k,quadratic=h,saving=u-k))
 for j,s in enumerate(sources):
  p={a:get(a,'panel'+str(j)) for a in fits}
  d={k:p['L'][:,:,i] for i,k in enumerate(['C','L','A','Half','Static','Gate','Alt'])}
  d.update(F=p['F'][:,:,1],Fstatic=p['F'][:,:,4])
  for a in 'RZV':d[a]=p[a][:,:,0]
  tag=dict(model=m,source=s)
  for a in 'RZ':
   n,u,k,h=p[a].mean((0,1))
   geometry.append(dict(**tag,arm=a,lift=u,cost=k,quadratic=h,saving=u-k))
  for a,x in d.items():
   scores.append(dict(**tag,arm=a,nll=x.mean(),ppl=np.exp(x.mean())))
  for a in ['R','Z','Gate']:
   for b in (['Static'] if a=='Gate' else ['Static','Gate','Half','Fstatic','Alt']):
    x=d[b]-d[a]
    lo,hi=np.quantile(((sw@x)*bs[s]).sum(1),[.025/66,1-.025/66])
    wins=int((x.mean(1)>0).sum())
    tests.append(dict(**tag,arm=a,against=b,saving=x.mean(),lo=lo,hi=hi,wins=wins,passed=bool(lo>0 and wins>=8)))
  print(m,s,' '.join(f'{a}={np.exp(x.mean()):.2f}' for a,x in d.items()))
for name in ['scores','tests','geometry','weights','curves']:write(name,globals()[name])
for a in ['R','Z','Gate']:print(a,sum(r['passed'] for r in tests if r['arm']==a))
