from matplotlib import pyplot as plt
import csv,numpy as np
r=list(csv.DictReader(open('sources.csv')))
fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True,sharex=True)
for ax,h in zip(axes,'DO'):
 def vals(k):return np.array([float(v['mean'])*1000 for v in r if v['arm']==h and v['effect']==k])
 q,d,n=map(vals,['quality','diversity','TT_vs_cross'])
 y=np.arange(4)[::-1]
 ax.barh(y+.16,q,height=.25,label='Quality',color='#166d78')
 ax.barh(y-.16,d,height=.25,label='Mixing benefit',color='#c56332')
 ax.scatter(n,y,c='#212d49',marker='D',label='Total',zorder=4,s=30)
 for j,t in enumerate(n):ax.text(t+1.2,y[j]-.09,f'{t:.2f}',va='center',fontsize=9)
 ax.axvline(0,color='#5b6276',lw=1)
 ax.set_yticks(y,['Europe PMC','Kubernetes','Reuters','BillSum'])
 ax.set_title('Dot attention' if h=='D' else 'Paired nonlinear query',loc='left',fontsize=12)
 ax.set_xlim(-15,34);ax.set_ylim(-.5,3.5)
 ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
 ax.spines[:].set_visible(False);ax.tick_params(length=0)
fig.subplots_adjust(left=.115,right=.98,top=.78,bottom=.25,wspace=.08)
fig.suptitle('Why do two specialist models beat a mixed pair?',fontsize=16,fontweight='bold')
fig.text(.53,.13,'Millinats saved per token by replacing the ordinary model with a second specialist',ha='center')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
fig.savefig('diversity.png',dpi=125)
