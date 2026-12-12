"""Visualize all four orthogonal responses and the intercept-only bound."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
x=json.loads((P/'geometry.json').read_bytes())
navy='#162e42'; dim='#465d71'; light='#d7e2e7'
blue='#2b628f'; teal='#00776b'; orange='#b75118'
bg='#f8fbfb'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.facecolor':bg,
                     'text.color':navy,'xtick.color':dim,'ytick.color':dim,
                     'axes.labelcolor':dim,'xtick.major.size':0,'ytick.major.size':0,
                     **{f'axes.spines.{s}':False for s in ('left','top','right','bottom')}})
fig=plt.figure(figsize=(13,8.4),dpi=160,facecolor=bg)
t=fig.text
t(.045,.93,'When a common shift cannot fix the rankings',fontsize=21,weight='bold')
t(.046,.882,'Four edited versions of the same prefix   /   Web   /   811 quartets per fit   /   2 paired seeds',color=dim,fontsize=13)
t(.046,.809,'A    What changed when we added labels?',weight='bold',fontsize=14)
t(.046,.767,'Dot decoder  ·  size of each response in log odds',color=dim)
t(.568,.809,'B    Can any common shift work?',weight='bold',fontsize=14)
t(.568,.767,'Exact condition for four strict wins  ·  illustrative gaps',color=dim)
ax=fig.add_axes([.185,.384,.322,.316])
ax.set_xscale('log')
ax.set_xlim(.00045,5)
ax.set_ylim(-.5,3.6)
ax.set_xticks([.001,.01,.1,1],['0.001','0.01','0.1','1'])
ax.minorticks_off()
ax.set_yticks([3,2,1,0],['Fixed preference','Value edit','Cue edit','Cue × value'])
ax.grid(axis='x',color=light)
ax.set_axisbelow(True)
ax.set_xlabel('Mean of seed RMS values  ·  log scale',labelpad=8)
a=np.array([np.mean([x[str(i)]['held']['dot'+arm]['rms'] for i in (8411,8412)],axis=0) for arm in 'NST'])
for i,y in enumerate([3,2,1,0]):
    ax.plot([a[:,i].min(),a[:,i].max()],[y,y],lw=1.6,c=dim,zorder=1)
for i,(arm,lab,col,shape) in enumerate(zip('NST',('Ordinary','Nearby sham','Direct'),(blue,orange,teal),('o','s','D'))):
    ax.scatter(a[i],np.arange(3,-1,-1)+[.12,0,-.12][i],color=col,s=48,marker=shape,label=lab,zorder=4)
ax.legend(loc='lower center',bbox_to_anchor=(.40,.93),frameon=False,ncol=3,columnspacing=1,handletextpad=.25,fontsize=10.5)
b=fig.add_axes([.60,.384,.341,.316])
b.set_xlim(-3.4,3.5)
b.set_ylim(-.7,3.15)
b.set_xticks(range(-3,4))
b.grid(axis='x',color=light)
b.set_axisbelow(True)
b.set_yticks([])
b.set_xlabel('V minus W logit gap  ·  move the dividing line',labelpad=8)
for y,name,yes,no in [(2.15,'Possible',[-.5,2.5],[-2.5,-1]),(.24,'Impossible',[-1.7,2.8],[-2.6,.7])]:
    ok=min(yes)>max(no)
    left,right=sorted([min(yes),max(no)])
    col=teal if ok else orange
    b.fill_between([left,right],y-.34,y+.34,color=col,alpha=.14)
    b.plot([left,right],[y,y],color=col,lw=2)
    b.text(-3.35,y+.60,name,weight='bold',color=col)
    b.text(3.45,y+.60,'A gap between classes' if ok else 'The classes overlap',ha='right',color=dim)
    for xx,marker,c,s in [(yes,'o',teal,'V'),(no,'s',orange,'W')]:
        b.scatter(xx,[y,y],s=80,marker=marker,color=c,zorder=4)
        for v in xx:b.text(v,y-.44,s,ha='center',color=c,weight='bold')
    if ok:b.plot([-.75,-.75],[y-.37,y+.42],ls='--',lw=1.7,color=navy)
t(.045,.259,'C    At the best possible shift for each quartet',fontsize=14,weight='bold')
for i,(q,title) in enumerate([('dot','Dot'),('silu','SiLU')]):
    xx=.046+i*.228
    counts=np.sum([x[str(j)]['held'][q+'T']['oracle'] for j in [8411,8412]],axis=0)
    t(xx,.192,title+'   '+str(counts[0])+' / 1,622',fontsize=17,color=teal,weight='bold')
    t(xx,.147,'Above 0.00001 margin   '+str(counts[1]),fontsize=10.4,color=dim)
t(.54,.206,'A shared bias can move the dividing line.',fontsize=12.5,weight='bold')
t(.54,.161,'It cannot reorder the four scores. The two V cases',fontsize=11.5)
t(.54,.125,'must already outrank both W cases.',fontsize=11.5)
t(.046,.058,'Post hoc diagnostic. The oracle sees every edit. Counts reuse the same rows in both seeds. The markers describe output logits.',color=dim,fontsize=10)
fig.savefig(P/'preference.png',facecolor=bg)
