import csv,numpy as np
def save(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
sources=['wire','reviews','xsum','arxiv','c4']
rng=np.random.default_rng(48603)
sample=lambda n:rng.multinomial(n,[1/n]*n,100000)/n
sw=sample(9)
bs={s:sample(32 if j<2 else 48) for j,s in enumerate(sources)}
scores=[];tests=[];paths=[]
names=['bayes','sham','half','refit','original','oracle']
for m in ['dot','radial']:
 for arm in 'LF':
  z=[dict(np.load(f'receipts/{m}-{i}-{arm}.npz')) for i in range(46101,46110)]
  for j,s in enumerate(sources):
   tag=dict(model=m,arm=arm,source=s)
   v=np.stack([r[f'pre{j}'] for r in z])
   path=np.stack([r[f'path{j}'] for r in z]).mean((0,1))
   mean=v.mean((0,1))
   a,sh,h,r,o,q=mean
   scores.append(dict(**tag,**dict(zip(names,mean)),**{n+'_ppl':np.exp(x) for n,x in zip(names,mean)},opportunity=h-q,cost=a-q,net=h-a))
   for pos,(w,w2,ba,sha,ha) in enumerate(path):
    paths.append(dict(**tag,position=pos+1,share=w,sd=np.sqrt(max(0,w2-w*w)),bayes=ba,sham=sha,half=ha,saving_to_date=(path[:pos+1,4]-path[:pos+1,2]).sum()))
   for i,k in enumerate(names[1:5],1):
    x=v[:,:,i]-v[:,:,0]
    lo,hi=np.quantile(((sw@x)*bs[s]).sum(1),[.025/80,1-.025/80])
    wins=int((x.mean(1)>0).sum())
    tests.append(dict(**tag,against=k,saving=x.mean(),lo=lo,hi=hi,wins=wins,passed=bool(lo>0 and wins>=8)))
   print(m,arm,s,'half,sham,refit,original savings and regret in millinats',np.round(1e3*np.array([h-a,sh-a,r-a,o-a,a-q]),2))
for k in names[1:5]:
 t=[r for r in tests if r['against']==k]
 print(k,sum(r['passed'] for r in t),sum(r['hi']<0 and r['wins']<=1 for r in t))
for k in ['tests','scores','paths']:save(k,globals()[k])
