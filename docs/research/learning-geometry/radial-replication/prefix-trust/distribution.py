from learn import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(12,6),sharex=True,sharey=True)
fig.subplots_adjust(top=.77,bottom=.2,left=.115,right=.96,wspace=.08)
ink='#142f42'
fig.text(.035,.91,'What does the hidden state add to the starting vote?',fontsize=19,weight='bold',color=ink)
fig.text(.035,.855,'Each ridge shows how much the hidden summary alone shifts the log odds of trusting the centered predictor.',fontsize=11,color=ink)
labels=['Reuters','Reviews','XSum','arXiv','C4','ACL','Wikipedia']
rows=[]
for ax,m in zip(axes,['dot','radial']):
 vals=[[] for _ in labels]
 for seed in range(46101,46110):
  name=f'{m}-{seed}-C.npz'
  with np.load('selected/'+name) as f,np.load('receipts/'+name) as dev,np.load('held/held-'+name) as held:
   for j in range(7):
    if j<5:
     d=dev[f'prefix{j}'];d=d[3*len(d)//4:]
    else:d=held[f'prefix{j-5}']
    v=((d[:,2:194]-f['mean'][2:])/f['scale'][2:]).clip(-6,6)@f['H'][3:]
    vals[j].extend(v)
 ax.axvline(0,ls='--',color=ink,alpha=.6,lw=1)
 ax.set_title(m.capitalize(),loc='left',weight='bold',color=ink)
 for j,v in enumerate(vals):
  c='#007e78' if j<5 else '#c2532b'
  b=np.linspace(min(v)-.5,max(v)+.5,161)
  hist,edges=np.histogram(v,b)
  t=(edges[1:]+edges[:-1])*.5
  density=np.exp(-.5*((t[:,None]-t[None,:])/.16)**2)@hist
  base=6-j
  ax.fill_between(t,base,base+density/density.max()*.73,color=c,alpha=.76)
  lo,med,hi=np.quantile(v,[.1,.5,.9])
  ax.plot([lo,hi],[base,base],color=ink,lw=2)
  ax.plot(med,base,marker='o',ms=5,color=ink)
  rows.append(dict(model=m,source=labels[j],mean=np.mean(v),std=np.std(v),p10=lo,median=med,p90=hi))
 ax.set_yticks(np.arange(7)+.2,labels[::-1])
 ax.tick_params(length=0,pad=5,colors=ink)
 for spine in ax.spines.values():spine.set_visible(False)
 ax.set_xlabel('Hidden contribution to log odds',color=ink)
fig.text(.035,.065,'Teal shows validation windows. Orange shows held windows. Lines span the 10th to 90th percentiles, with a dot at the median.',color=ink)
fig.text(.035,.024,'All nine starts pooled. Each curve has its own height scale. The intercept, rare count and prefix likelihood contributions are excluded.',color=ink)
with open('distribution.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
plt.savefig('distribution.png',dpi=170)
plt.savefig('/private/tmp/kam-dist-review.png',dpi=80)
