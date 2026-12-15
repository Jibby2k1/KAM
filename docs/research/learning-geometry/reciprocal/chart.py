import csv
import numpy as np
from matplotlib import pyplot as plt

def read(name):
    with open(name+'.csv') as f:
        return list(csv.DictReader(f))

g = read('gates')
panels = dict(wire='Reuters',bill='BillSum',abstract='Europe PMC',kube='Kubernetes')
arms = dict(S1='Borrow   1',R1='Shuffle   1',S2='Borrow   2',R2='Shuffle   2')
axes = {'O':'Random perpendicular', 'P':'Diagonal'}
def point(p,a,t,k):
    r, = [r for r in g if (r['panel'],r['axis'],r['test']) == (p,a,t+'-'+k)]
    return [float(r[v]) for v in ('mnat','low','high','sign')]

bg='#faf9f6'
ink='#19314b'
fig,axs=plt.subplots(2,4,figsize=(13,7.1),sharex=True,sharey=True)
fig.patch.set_facecolor(bg)
fig.subplots_adjust(left=.135,right=.98,top=.765,bottom=.185,wspace=.1,hspace=.30)
fig.text(.043,.926,'Which weights does each model prefer?',color=ink,fontsize=22,weight='bold')
fig.text(.044,.867,'Each dot shows the cost of switching away from the weights used in training. Positive values favor keeping them.',fontsize=12,color=ink)
colors=['#1864a0','#bf571f']
for row,a in enumerate(axes):
    for col,p in enumerate(panels):
        ax=axs[row,col]
        ax.set_facecolor(bg)
        ax.spines[:].set_visible(False)
        if not row: ax.set_title(panels[p],weight='bold',color=ink,pad=14)
        ax.axvline(0,color='#67717c',lw=1)
        for j,t in enumerate(arms):
            for n,k in enumerate(['original','edited']):
                v,l,h,s=point(p,a,t,k)
                y=3-j+.13-.26*n
                ax.plot([l,h],[y,y],color=colors[n],lw=1.25)
                ax.plot(v,y,marker='<' if s==-1 else ['o','s'][n],ms=5,color=colors[n],mfc=colors[n] if s!=0 else bg)
        ax.set_yticks(range(4),list(arms.values())[::-1])
        ax.set_ylim(-.5,3.5)
        ax.tick_params(length=0,pad=5,colors=ink,labelsize=10)
        ax.locator_params(axis='x',nbins=4)
        if col==0: ax.set_ylabel(axes[a],color=ink,labelpad=12,weight='bold',fontsize=10)
fig.text(.044,.092,'●   Trained with original weights',color=colors[0],weight='bold')
fig.text(.352,.092,'■   Trained with replacements',color=colors[1],weight='bold')
fig.text(.692,.092,'Loss increase in millinats per token',color=ink)
fig.text(.044,.038,'Bars adjust for 96 tests. Filled markers pass the rule. Left triangles favor switching. Numbers indicate layers.',color=ink)
fig.savefig('reciprocal.png',dpi=170)
