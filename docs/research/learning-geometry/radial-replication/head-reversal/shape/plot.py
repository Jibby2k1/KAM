"""Draw only the observed range and the endpoint-based interpolation."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
root = Path(__file__).resolve().parent
with (root / "fits.csv").open() as f:
    rows = list(csv.DictReader(f))
ink = '#14283f'
colors = ['#067b78','#b34222']
plt.rcParams.update({'font.size':11, 'text.color':ink, 'axes.labelcolor':ink,'axes.titlecolor':ink,
                    'xtick.color':ink,'ytick.color':ink,'axes.spines.right':False,'axes.spines.top':False,
                    'axes.edgecolor':'#9baab5','axes.spines.left':False,'axes.spines.bottom':False})
fig, axes = plt.subplots(1,3,figsize=(13,4.7))
fig.subplots_adjust(left=.07,right=.98,wspace=.33,top=.73,bottom=.25)
fig.text(.034,.91,'One symmetric penalty, two different effects on cancellation',fontsize=18,weight='bold')
fig.text(.034,.835,'Mean CC + CS gain along the patch direction     •     96 matched fits per map     •     Higher means lower loss',fontsize=12)
for i, (name,title) in enumerate([('aligned','Aligned map'),('conjugate','Orientation control')]):
    ax = axes[i]
    data = [r for r in rows if r['map']==name]
    def read(term):
        return 1000*np.array([[float(r[h+'_'+term]) for h in ['cc','cs']] for r in data])
    s = read('slope').sum(1).mean()
    e = read('even').sum(1).mean()
    t = np.linspace(0,1,101)
    ax.axhline(0,color='#a8b9c8',lw=1)
    ax.plot(t,t*s,'--',color='#647387',lw=1.8,label='Slope')
    ax.plot(t,t*s+e*t*t,color=colors[i],lw=2.7,label='Quadratic')
    ax.scatter([0,.5,1],[0,read('observed_half').sum(1).mean(),read('plus').sum(1).mean()],s=65,
               c='white',edgecolor=ink,lw=1.6,label='Observed',zorder=3)
    ax.set(xticks=[0,.5,1],xlabel='Step',ylim=(-.65,1.18),yticks=[-.5,0,.5,1])
    ax.set_title(title,weight='bold',loc='left')
    ax.grid(axis='y',alpha=.16)
    if i==0: ax.set_ylabel('Joint gain, millinats per target')
    for j, model in enumerate(['linear_half','quad_half']):
        vals = np.abs(read(model)-read('observed_half')).ravel()*1000
        y = j+i*2
        a = axes[2]
        a.scatter(np.sort(vals),y+np.linspace(-.17,.17,len(vals)),c=colors[i],s=6,alpha=.38,lw=0)
        a.scatter(vals.mean(),y,c=ink,s=34,marker='D',zorder=3)
        a.text(vals.mean(),y-.26,f'{vals.mean():.3f}',ha='center',fontsize=10)
axes[0].legend(loc='upper left',frameon=False,fontsize=9)
a.set_xscale('log')
a.set(yticks=[0,1,2,3],yticklabels=['Slope','Quadratic']*2,ylim=(3.45,-.65),xlim=(.0001,500),
      xticks=[.001,.1,10,100],xticklabels=['.001','.1','10','100'],xlabel='Absolute error, micronats (log scale)')
a.set_title('Half-step error per recipient',weight='bold',loc='left')
a.grid(axis='x',alpha=.15)
for j,tick in enumerate(a.get_yticklabels()): tick.set_color(colors[j//2])
fig.text(.034,.048,'Quadratic uses the slope at zero and both ±1 endpoints. Half-step observations were excluded from the formula. Diamonds show mean error.',fontsize=10)
fig.savefig(root/'shape.png',dpi=165)
