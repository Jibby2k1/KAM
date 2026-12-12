"""Render measured decomposition and score curves with NumPy and Matplotlib."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import json
P=Path(__file__).resolve().parent
d=json.loads((P/'DECOMPOSITION.json').read_text())['results']
m=json.loads((P/'surfaces.json').read_text())
ink='#142a40';gray='#4a6377';green='#007f76';red='#c35128';blue='#3865ae'
fig=plt.figure(figsize=(13,6),facecolor='white')
plt.rcParams.update({'font.size':10,'axes.titleweight':650,'axes.titlecolor':ink,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray})
fig.text(.052,.915,'Where does the prediction go wrong?',size=21,color=ink,weight='bold')
fig.text(.052,.853,'The product stays constant as one input grows. The learned probability can cross 50% anyway.',size=13,color=gray)
a=fig.add_axes([.067,.26,.374,.465])
x=np.linspace(0,2,65)
p=1/(1+np.exp(.4))
a.axhline(p,color=green,ls='--',lw=2,label='Correct probability')
a.axhline(.5,color='#798c9e',lw=1)
for k,c,marker in [('sgd',blue,'o'),('adam',red,'s')]:
    y=np.asarray(m[k]['path'])[-1,1,64:,1]
    a.plot(x,y,color=c,lw=2.4,label=k.upper(),marker=marker,markevery=16,ms=6)
    a.text(2.04,y[-1],f'{100*y[-1]:.1f}%',color=c,va='center',weight='bold')
a.set_ylim(.36,.61); a.set_xlim(-.03,2.38)
a.set_xticks([0,1,2],['(1, −1)','(2, −½)','(4, −¼)'])
a.set_yticks([.4,.45,.5,.55,.6],['40%','45%','50%','55%','60%'])
a.set_xlabel('Input pair on the same curve   ·   xy = −1,  h = 1',labelpad=9)
a.legend(ncol=1,loc='upper left',frameon=False,fontsize=9)
a.set_title('1   The same question in different units',loc='left',pad=16,fontsize=12)
b=fig.add_axes([.572,.26,.385,.465])
b.set_title('2   Extra loss across all four signs',loc='left',pad=16,fontsize=12)
for j,k in enumerate(['adam','sgd']):
    row=d[k]['change']
    u,v=[row[f]['mean'] for f in ('coefficient','remaining')]
    assert abs(u+v-row['regret']['mean'])<1e-8
    b.barh(j,u,height=.58,color=blue,label='Cost fixed by interaction' if not j else None)
    b.barh(j,v,left=u,height=.58,color=green,label='Other score errors' if not j else None)
    b.text(u/2,j,f'{u:.1f}',ha='center',va='center',color='white',weight='bold')
    b.text(u+v/2,j,f'{v:.1f}  ({v/(u+v):.0%})',ha='center',va='center',color='white',weight='bold')
    b.text(u+v+4,j,f'{u+v:.1f}',ha='left',va='center',color=ink,weight='bold')
b.set_xlim(0,296);b.set_ylim(-.56,2.12);b.set_yticks([0,1],['Adam','SGD'])
b.legend(loc='upper left',frameon=False,fontsize=9)
b.set_xlabel('Increase in excess log loss at 4×   ·   millinats per example',labelpad=9)
for ax in (a,b):
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#becdda')
    ax.tick_params(length=0,pad=7);ax.set_axisbelow(True)
a.grid(axis='y',color='#e3ebef');b.grid(axis='x',color='#e3ebef')
fig.text(.052,.075,'512 paired training streams per optimizer   /   512 updates   /   synthetic binary prediction with two fixed keys',size=10,color=ink,weight=600)
fig.text(.052,.036,'Right panel averages over the known data law. The decomposition uses the true mean probability at each rectangle of signs.',size=10,color=gray)
fig.savefig(P/'rectangle.png',dpi=170)
