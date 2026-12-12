import numpy as np,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
d=json.load(open('results.json'))
m=np.array([r['metrics'] for r in d.values()])[:,:,1].mean(3)
a=1000*(m[:,:,:,:2,1,2,0]-m[:,:,:,:2,1,4,0])
fig,ax=plt.subplots(figsize=(10.5,5.5))
fig.subplots_adjust(top=.74,bottom=.205,left=.13,right=.948)
fig.patch.set_facecolor('#f9f8f4');ax.set_facecolor('#f9f8f4')
fig.text(.055,.90,'The winning method depends on which pairs we count',fontsize=18,weight='bold',color='#132843')
fig.text(.055,.83,'Refit versus frozen correction   /   Calibrated millinats per token   /   Two architectures and nine starts',fontsize=11,color='#39526c')
ax.spines[:].set_visible(False);ax.axvline(0,color='#425269',lw=1.3)
ax.set_yticks(range(4),['FineWeb','C4','arXiv','PubMed']);ax.tick_params(length=0,pad=7)
ax.set_ylim(3.51,-.51);ax.set_xlim(-23,21);ax.grid(axis='x',alpha=.18)
for i in range(4):
 u=a[:,:,i].mean((0,1))
 ax.plot(u,[i,i],color='#a4abb0',lw=2)
 for j,(symbol,col) in enumerate([('o','#b94d20'),('D','#06776c')]):
  ax.scatter(a[:,:,i,j].flatten(),i+np.linspace(-.125,.125,18),color=col,s=8,alpha=.3)
  ax.scatter(u[j],i,s=70,marker=symbol,color=col,zorder=5)
  ax.text(u[j],i-.23,f'{u[j]:+.2f}',ha='center',va='center',color=col,weight='bold')
ax.set_xlabel('←  Frozen correction wins                                    Retraining wins  →',labelpad=10)
fig.text(.115,.04,'●   Original frequencies',color='#b94d20',weight='bold')
fig.text(.42,.04,'◆   Shared pair frequencies',color='#06776c',weight='bold')
fig.text(.72,.04,'Small points show each fit.',color='#39526c')
fig.savefig('reversal.png',dpi=150)
