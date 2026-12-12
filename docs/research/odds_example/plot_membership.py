"""Visualize the cost and calibration of predicting support membership."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
from matplotlib.lines import Line2D

INK='#142f44'
MUTED='#50687c'
KEY='#008577'
ODDS='#315dac'
STOCK='#9d562e'
PALE='#cdd9e3'
NAMES=[('diagnostic','Web diagnostic'), ('apnic','APNIC'), ('datacite','DataCite')]
ACTIONS=[('combined','Original mass',STOCK,'o'),('spline14','Odds spline',ODDS,'s'),('geometry','Geometry',KEY,'D')]


def plot(data,path):
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
         'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':MUTED,
         'text.color':INK,'axes.titlecolor':INK,'xtick.color':MUTED,'ytick.color':MUTED,
         'font.family':'DejaVu Sans','font.size':11,
         'xtick.major.size':0,'ytick.major.size':0})
    fig=plt.figure(figsize=(15,8.5),facecolor='white')
    fig.text(.055,.933,'Can a reader tell when the next token is in memory?',weight='bold',size=23)
    fig.text(.055,.885,'Only the probability of a hit can change. A gain of one millinat saves 0.001 nats of token loss.',size=13,color=MUTED)
    layout=fig.add_gridspec(2,3,left=.090,right=.95,bottom=.16,top=.77,hspace=.67,wspace=.35,height_ratios=[1,1])
    panels=[]
    for column,(role,name) in enumerate(NAMES):
        block=data['scores'][role]
        ax=fig.add_subplot(layout[0,column])
        panels.append(ax)
        ax.set_title(name+'   ·   '+f"{block['targets']:,} targets",loc='left',fontsize=13,weight='bold',pad=16)
        ax.axvline(0,color=PALE,lw=1.6,zorder=0)
        ticks=[]
        for key,label,y,color in [('combined','Original mass',3,STOCK),('spline14','Odds spline',2,ODDS),
                                  ('affine','Affine',1,MUTED),('odds_only','Native odds†',0,INK)]:
            g=block['geometry_over'][key]
            lo,hi=[1000*v for v in g['interval']]
            center=1000*g['mean']
            ax.plot([lo,hi],[y,y],color=color,lw=2.5)
            ax.plot([center],[y],marker='D',color=color,ms=7,zorder=2,mec='white',mew=1)
            ticks.append((y,label))
            if key=='combined':
                ax.text(.98,.934,f"{center:+.2f}",ha='right',va='center',color=STOCK,weight='bold',
                    transform=ax.transAxes,bbox={'facecolor':'white','alpha':.95,'edgecolor':'none','pad':.4})
        ax.set_ylim(-.65,4.12)
        ax.set_yticks([t[0] for t in ticks],[t[1] for t in ticks] if not column else [])
        ax.set_xlabel('Geometry gain, millinats per token',labelpad=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        bx=fig.add_subplot(layout[1,column])
        bx.axhline(0,color=PALE,lw=1.6,zorder=0)
        vals=[]
        for key,label,color,marker in ACTIONS:
            row=block['levels'][key]
            points=[(p/n,(y-p)/n,n/(3*block['targets'])) for n,p,y in row['pooled_deciles'] if n]
            xs,ys,weights=zip(*points)
            vals.extend(ys)
            bx.plot(xs,ys,color=color,lw=1.3,alpha=.85)
            bx.scatter(xs,ys,s=[18+150*w for w in weights],color=color,marker=marker,lw=.6,edgecolor='white',zorder=2)
        bx.set_xlim(0,1)
        bx.xaxis.set_major_formatter(PercentFormatter(1,0))
        bx.yaxis.set_major_formatter(PercentFormatter(1,0))
        bx.set_xlabel('Predicted hit probability',labelpad=8)
        bx.yaxis.set_major_locator(MaxNLocator(nbins=5))
        if not column:
            bx.set_ylabel('Observed minus predicted',labelpad=9,fontsize=10)
        bx.set_title('Perplexity   '+'   →   '.join(f"{block['levels'][key]['ppl']:.3f}" for key in ('combined','geometry')),
                     loc='left',fontsize=12,weight='bold',pad=13)
    l=min(a.get_xlim()[0] for a in panels)
    r=max(a.get_xlim()[1] for a in panels)
    for a in panels:a.set_xlim(l,r)
    lim=max(max(abs(v) for v in ax.get_ylim()) for ax in fig.axes[1::2])
    for ax in fig.axes[1::2]:ax.set_ylim(-lim,lim)
    keys=[Line2D([],[],color=c,marker=m,linestyle='-',ms=6,label=n) for _,n,c,m in ACTIONS]
    fig.legend(handles=keys,loc='lower left',bbox_to_anchor=(.046,.022),ncols=3,frameon=False,fontsize=10)
    fig.text(.385,.059,'Bars show paired 95% intervals by host or date. Larger points represent more predictions.',size=10,color=MUTED)
    fig.text(.385,.029,'† Adds only native odds to the eight-parameter spline. All three sources were previously opened.',size=10,color=MUTED)
    fig.savefig(path,dpi=150,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    plot(json.loads(Path(sys.argv[1]).read_text()),sys.argv[2])
