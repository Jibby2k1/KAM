"""Rebuild binding-results.png from aggregate data using NumPy and Matplotlib."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
root=Path(__file__).resolve().parent
load=lambda f:json.loads((root/f).read_bytes())
src,comp,nat=map(load,['AGG.json','competition.json','natural.json'])
ink='#152d40'
sub='#435b69'
teal='#007668'
orange='#b45519'
blue='#2c5c9e'
grid='#d6e1e7'
bg='#f7faf9'
panels=['held','joss']
names=['Web','JOSS']
colors=[teal,blue]
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'axes.facecolor':bg,'text.color':ink,
                     'xtick.color':sub,'ytick.color':sub,'axes.labelcolor':sub,'xtick.major.size':0,'ytick.major.size':0})
fig=plt.figure(figsize=(13,8.6),dpi=160,facecolor=bg)
txt=fig.text
txt(.045,.939,'The lookup follows the rule before training starts',fontsize=22,weight='bold')
txt(.046,.895,'Dot decoder trained with the combined reader   /   8 seeds   /   811 Web and 1,626 JOSS prefixes',color=sub,fontsize=13)
txt(.046,.826,'A    Does the answer flip on all four edits?',weight='bold',fontsize=14)
txt(.544,.826,'B    Which cases does the reader solve?',weight='bold',fontsize=14)
txt(.046,.79,'Complete quartets at each checkpoint',color=sub)
txt(.544,.79,'Combined reader after 512 updates, by repeated token',color=sub)
a=fig.add_axes([.092,.47,.365,.276])
b=fig.add_axes([.632,.47,.319,.276])
a.grid(axis='y',color=grid)
a.set_axisbelow(True)
a.set_ylim(-7,110)
a.set_xlim(-.15,4.93)
a.set_yticks([0,25,50,75,100])
a.yaxis.set_major_formatter(PercentFormatter(100,0))
a.set_xticks(range(5),src['ages'])
a.set_xlabel('Training updates  ·  checkpoints equally spaced',labelpad=7)
for i,(p,c) in enumerate(zip(panels,colors)):
    s=src[p]['summary']
    y=100*np.array(s['M']['all']['dot_J']['complete'])
    assert y[0]==100 and max(s['B']['all']['dot_J']['complete'])==0
    a.plot(y,color=c,marker=['o','s'][i],lw=2.5,ms=6,ls=['-','--'][i])
    a.text(4.11,y[-1]+[-4.6,5][i],names[i],color=c,va='center',weight='bold')
a.plot(np.zeros(5),color=orange,lw=2.5,marker='D',ms=5)
a.text(2,8,'Bare decoder and one-token vote   0%',ha='center',color=orange,weight='bold',fontsize=10.7)
a.text(.94,65,'Both start at 100% with the lookup',ha='left',color=sub,fontsize=10.2)
b.set_xlim(0,123)
b.set_ylim(-.55,4.1)
b.set_yticks([3.55,2.75,1.03,.23],['Web','JOSS','Web','JOSS'])
b.set_xticks([0,50,100])
b.xaxis.set_major_formatter(PercentFormatter(100,0))
b.set_axisbelow(True)
b.grid(axis='x',color=grid)
for i,subtype in enumerate(['space','nonspace']):
    b.text(-32,3.15-i*2.52,['Space','Other'][i],ha='center',va='center',weight='bold',fontsize=11)
    for j,(p,c) in enumerate(zip(panels,colors)):
        y=3.55-i*2.52-j*.8
        z=comp[p]['dot_J']['threshold'][subtype]
        v=z['complete']*100
        b.barh(y,v,color=c,height=.56)
        b.text(2.5,y,f"{z['rows']:,} rows",color='white',fontsize=10,va='center')
        b.text(v+2.1,y,f'{v:.1f}%',color=c,va='center',weight='bold')
txt(.046,.333,'C    Does the same vote help on the actual next token?',weight='bold',fontsize=14)
txt(.046,.296,'Unedited text only. Positive values favor the named intervention. Scales differ across the two comparisons.',color=sub)
for i,arm in enumerate(['original','tie']):
    x0=[.09,.594][i]
    ax=fig.add_axes([x0,.118,.32,.09])
    ax.set_xlim([(-15,208),(-1.55,9.4)][i])
    ax.set_ylim(-.52,1.52)
    ax.grid(axis='x',color=grid)
    ax.axvline(0,color=ink,lw=1.25)
    ax.set_yticks([1,0],names)
    ax.set_xticks([[0,50,100,150,200],[0,2,4,6,8]][i])
    txt(x0,.239,['Correct long vote vs swapped vote','Remove a contrary preference by tying'][i],weight='bold',fontsize=11.4)
    for j,(p,c) in enumerate(zip(panels,colors)):
        z=nat[p]['measures']['dot_J'][arm]
        v=z['mean']*1000
        lo,hi=np.array(z['interval'])*1000
        ax.plot([lo,hi],[1-j,1-j],color=c,lw=2.3)
        ax.plot(v,1-j,'o',color=c)
        ax.text(1.035,.75-.50*j,f'{v:+.2f}',color=c,transform=ax.transAxes,va='center',weight='bold')
txt(.047,.035,'Millinats saved per selected token with descriptive 95% intervals over seeds and whole hosts or papers. Both panels were previously examined.',color=sub,fontsize=10.2)
fig.savefig(root/'binding-results.png',facecolor=bg)
