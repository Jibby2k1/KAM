import csv,numpy as np,matplotlib.pyplot as plt
from pathlib import Path
root=Path(__file__).resolve().parent
def rows(name):return list(csv.DictReader((root/name).open()))
a=rows('joint-tests.csv')
fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True,gridspec_kw={'width_ratios':[1,1]})
for j,k in enumerate(['R_vs_B','RDR_vs_BDR']):
 ax=axes[j]
 for i,(h,m) in enumerate([('H','dot'),('H','radial'),('S','dot'),('S','radial')]):
  r,=[x for x in a if x['model']==m and x['contrast']==h+'_'+k+'_nll']
  x,l,u=[float(r[i])*1000 for i in ['mean','low','high']]
  c='#147768' if m=='dot' else '#a25029'
  ax.plot([l,u],[i,i],lw=3,color=c)
  ax.scatter(x,i,c=c,s=54,zorder=3)
  ax.text(x,i-.19,f'{x:.2f}',ha='center',color=c,weight='bold')
 ax.set_title(['Original outputs','Same refitting procedure'][j],pad=11)
 ax.set_ylim(3.5,-.6);ax.set_xlim(0,[110,11][j]);ax.set_xlabel('Millinats saved per token')
 ax.grid(axis='x',alpha=.2);ax.spines[:].set_visible(False);ax.tick_params(length=0)
axes[0].set_yticks(range(4),['Hard · dot','Hard · radial','Transition · dot','Transition · radial'])
fig.suptitle('How much of the training gain survives refitting?',fontsize=16,weight='bold')
fig.text(.13,.03,'Axes differ by a factor of ten. Intervals adjust for 36 contrasts on 128 previously examined papers.',fontsize=10)
fig.tight_layout(rect=[0,.08,1,.96]);fig.savefig(root/'history-geometry.png',dpi=165)
