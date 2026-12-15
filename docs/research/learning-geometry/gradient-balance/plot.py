import csv, numpy as np,matplotlib.pyplot as plt
r=list(csv.DictReader(open('trace.csv')))
fig,axs=plt.subplots(1,2,figsize=(10.8,4.9))
fig.subplots_adjust(left=.093,right=.963,bottom=.22,top=.704,wspace=.29)
ink='#193246';teal='#00786d';rust='#b54b23'
fig.text(.035,.901,'Can we reconstruct the missing gradient?',weight='bold',size=18,color=ink)
fig.text(.035,.805,'Recomputed from the other maps',weight='bold',size=12,color=teal)
fig.text(.48,.805,'Omitted entirely',weight='bold',size=12,color=rust)
for i,ax in enumerate(axs):
 for k,c in zip(['','foil_'],[teal,rust]):
  a=np.array([float(t[k+['logit','state'][i]]) for t in r]).reshape(16,12)
  z=np.arange(1,13)
  a=np.maximum(a,1e-17)
  ax.fill_between(z,a.min(0),a.max(0),alpha=.13,color=c)
  ax.plot(z,np.median(a,0),color=c,lw=2,marker='.',ms=6)
 ax.set_yscale('log');ax.set_ylim(4e-18,.2);ax.set_yticks([1e-16,1e-12,1e-8,1e-4,1e-1])
 ax.set_xticks([1,3,6,9,12]);ax.set_xlabel('Training step');ax.set_title(['Logits before update','Weights after update'][i],weight='bold',color=ink)
 ax.spines[['top','right']].set_visible(False)
 ax.grid(axis='y',alpha=.22)
axs[0].set_ylabel('Maximum absolute error')
fig.text(.035,.042,'Median and range of 16 short CPU runs vs ordinary training. Values below 10⁻¹⁷ are drawn at the floor. Double precision.',size=10)
fig.savefig('balance.png',dpi=175)
