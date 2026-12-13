import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,csv
rows=list(csv.DictReader(open('tests.csv')))
ink='#193349';green='#007969';red='#b64c24';bg='#fcfbf7'
fig,axes=plt.subplots(1,3,figsize=(13.8,5.5),sharey=True)
fig.subplots_adjust(left=.10,right=.97,top=.69,bottom=.24,wspace=.18)
fig.set_facecolor(bg)
fig.text(.034,.896,'Does the article’s own history earn its weight?',color=ink,size=21,weight='bold')
fig.text(.034,.811,'Each point shows a change in log loss over 150 targets. Positive values favor the change named above each panel.',color=ink,size=12)
for ax,(key,label) in zip(axes,[('Dispersion','Random donor → mean weight'),('Matching','Mean weight → own history'),('Position','One fitted weight → three periods')]):
 ax.set_facecolor(bg);ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=5,colors=ink)
 ax.axvline(0,color=ink,alpha=.55,lw=.9)
 ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True)
 ax.set_title(label,pad=13,color=ink,size=12)
 ax.set_yticks(range(5),['Reuters','Reviews','XSum','arXiv','C4'])
 for j,(m,a,c,mk) in enumerate([('dot','L',green,'o'),('radial','L',red,'o'),('dot','F',green,'^'),('radial','F',red,'^')]):
  v=[r for r in rows if r['test']==key and r['period']=='all' and r['model']==m and r['arm']==a]
  l,x,h=np.array([[float(r[k])*1000 for k in ('lo','saving','hi')] for r in v]).T
  ax.errorbar(x,np.arange(5)+(j-1.5)*.18,xerr=[x-l,h-x],fmt=mk,ms=5,lw=1.2,color=c,mfc=c if a=='L' else bg,label=m+(' full' if a=='L' else ' local'))
axes[0].invert_yaxis()
fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='lower left',bbox_to_anchor=(.035,.06),frameon=False)
fig.text(.59,.097,'Millinats per target   /   Separate horizontal scales',color=ink,size=11)
fig.text(.04,.028,'Intervals adjusted across 800 tests. Other articles supply diagnostic controls only. These are previously evaluated documents.',color=ink,size=10)
fig.savefig('dispersion.png',dpi=150)
