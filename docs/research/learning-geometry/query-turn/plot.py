import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
import numpy as np,csv
from pathlib import Path
def read(k):return list(csv.DictReader(Path(k+'.csv').read_text().splitlines()))
data=read('orbit');shape=read('shape')
ink='#192f48';teal='#006d68';rust='#b14629';gray='#66788f'
cm=LinearSegmentedColormap.from_list('turn',[rust,'#f2eee7',teal])
fig=plt.figure(figsize=(11.8,5.3))
fig.text(.045,.914,'What changes when the query turns?',color=ink,weight='bold',fontsize=19)
fig.text(.045,.84,'Random perpendicular queries   /   first block   /   average over 16 training starts',color=ink,fontsize=11)
for j,k in enumerate(['ON','OC']):
 ax=fig.add_axes([.034+.26*j,.255,.196,.436],projection='polar')
 ax.set_theta_zero_location('N');ax.set_theta_direction(-1)
 v=np.array([float(r['correlation']) for r in data if r['arm']==k and r['block']=='1'])
 ax.grid(False);ax.spines['polar'].set_visible(False)
 ax.pcolormesh(np.linspace(-np.pi/360,2*np.pi-np.pi/360,361),[.54,1],v[:-1][None,:],cmap=cm,vmin=-1,vmax=1,shading='flat')
 ax.set_xticks(np.arange(4)*np.pi/2,['0°','90°','180°','270°']);ax.set_yticks([])
 ax.tick_params(axis='x',pad=0,labelsize=9,colors=ink)
 ax.text(0,0,f'{v[90]:.2f}',weight='bold',ha='center',va='center',fontsize=16,color=ink)
 fig.text(.132+.26*j,.766,['Original','Centered'][j],ha='center',weight='bold',color=ink,fontsize=12)
fig.text(.265,.165,'Center number = similarity after a 90° turn at step 512',color=ink,ha='center',fontsize=9)
bar=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-1,1),cmap=cm),cax=fig.add_axes([.095,.099,.35,.026]),orientation='horizontal')
bar.set_ticks([-.98,0,.98],labels=['Opposite','Zero','Same']);bar.outline.set_visible(False);bar.ax.tick_params(length=0,colors=ink,labelsize=9)
ax=fig.add_axes([.591,.235,.365,.47])
for key,c,name in [('ON',teal,'Original'),('OC',rust,'Centered')]:
 r=[row for row in shape if row['arm']==key and row['block']=='1']
 ax.plot(range(5),[100*float(row['two']) for row in r],color=c,marker='o',lw=2,label=name)
ax.spines[:].set_visible(False);ax.tick_params(length=0,colors=ink)
ax.grid(axis='y',color='#dee4eb');ax.set_axisbelow(True)
ax.set_xticks(range(5),['1','32','128','256','512']);ax.set_ylim(43,102)
ax.set_yticks([50,65,80,95],['50%','65%','80%','95%'])
ax.set_title('Twice-per-turn share of angular variance',fontsize=11,weight='bold',color=ink,pad=17)
ax.set_xlabel('Training update',color=ink,labelpad=8)
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2,frameon=False)
fig.savefig('turn.png',dpi=155)
