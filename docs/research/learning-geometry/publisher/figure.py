"""Run with Python 3.10+, Matplotlib and NumPy. Reads only the aggregate scores."""
from pathlib import Path
import math,json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parent
d=json.loads((P/'scores.json').read_bytes())
r=d['scopes']['date']
a,c=r['arms'],r['contrasts']
assert d['decision']['combined'] and len(c)==9
for arm,v in a.items():
    assert abs(math.exp(v["nll"]["mean"])-v["ppl"])<1e-10
for key,obj in c.items():
    left,right=key.split('_vs_')
    assert min(obj['seeds'])>(.1 if left=='adaptive' else 0)
    assert obj['adjusted'][0]>0
    assert abs(1000*(a[right]['nll']['mean']-a[left]['nll']['mean'])-obj['mean'])<1e-9
categories=r["partitions"]["categories"]
assert sum(v["n"] for v in categories.values())==r["targets"]
ink='#152e46'; light='#52677a'; line='#dbe4e8'; amber='#b65625'; green='#007b73'; grey='#59799a'; bg='#fbfcfa'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'xtick.color':light,'ytick.color':ink,'axes.labelcolor':light,'axes.edgecolor':line,'axes.facecolor':bg})
fig=plt.figure(figsize=(13.5,7.35),facecolor=bg)
def note(x,y,s,n=12,color=ink,bold=False):
    fig.text(x,y,s,fontsize=n,color=color,weight='bold' if bold else 'normal',va='center')
note(.042,.94,'Why keeping a shorter match helps',22,ink,True)
note(.042,.878,'Journal of Open Source Software    /    227 papers    /    306,649 targets    /    3 frozen decoders',12,light)
note(.042,.773,'What changed for the correct token?',14,ink,True)
note(.042,.72,'Contribution to total log loss saved vs one-token copy',10.5,light)
note(.573,.773,'Does adaptation add anything?',14,ink,True)
note(.573,.72,'Adaptive blend vs each control, adjusted intervals',10.5,light)
def style(ax,lim,marks):
    ax.set_xlim(*lim)
    ax.set_xticks(marks)
    ax.set_yticks([])
    ax.set_axisbelow(True)
    ax.grid(axis='x',color=line,linewidth=.85)
    for e in ax.spines.values():e.set_visible(False)
    ax.axvline(0,color=ink,lw=1,zorder=1)
    ax.tick_params(length=0,pad=6,labelsize=10)
    ax.set_xlabel('Millinats saved per target',labelpad=10,fontsize=10.5)
ax=fig.add_axes([.17,.302,.345,.354])
style(ax,(-77,77),[-60,-30,0,30,60])
ax.set_ylim(-.55,2.65)
for i,(name,keys) in enumerate([('Boosted',['boosted']),('Excluded',['lost']),('Net gain',list(categories))]):
    y=2-i
    ax.text(-81,y,name,ha='right',va='center',weight='bold')
    for arm,shift,col in [('long',.17,amber),('adaptive',-.17,green)]:
        val=sum(categories[k][arm+'_vs_copy']['mean'] for k in keys)
        if i==2: assert abs(val-1000*(a['copy']['nll']['mean']-a[arm]['nll']['mean']))<1e-9
        ax.barh(y+shift,val,height=.245,color=col,zorder=2)
        ax.text(val+np.sign(val)*2.5,y+shift,f'{val:+.1f}',ha='left' if val>0 else 'right',va='center',fontsize=10,color=col,weight='bold')
ax.legend(handles=[Line2D([0],[0],lw=6,color=col,label=key) for col,key in [(amber,'Long only'),(green,'Adaptive blend')]],loc='upper center',bbox_to_anchor=(.48,-.30),frameon=False,ncol=2,fontsize=10.5)
ax=fig.add_axes([.718,.302,.24,.354])
style(ax,(-.6,43),[0,10,20,30,40])
ax.set_ylim(-.6,4.6)
for i,(key,title) in enumerate([('copy','One-token copy'),('long','Long only'),('random','Random routing'),('constant','Fixed blend'),('support','Length + count')]):
    y=4-i
    v=c['adaptive_vs_'+key]
    lo,hi=v['adjusted']
    ax.text(-1.7,y,title,ha='right',va='center',fontsize=10.5)
    ax.plot([lo,hi],[y,y],color=green,lw=3,solid_capstyle='round')
    ax.scatter(v['mean'],y,s=45,c=ink,zorder=3)
    ax.text(hi+1.1,y,f"{v['mean']:.2f}",va='center',fontsize=10,color=green,weight='bold')
note(.573,.168,'Positive values favor the adaptive blend.',10.5,green,True)
fig.add_artist(Line2D([.041,.96],[.124,.124],transform=fig.transFigure,linewidth=1.3,color=line))
note(.042,.083,'Net includes 223 reduced-weight targets. For 119,424 absent tokens, all three equal-weight readers paid the same penalty.',10.3,light)
note(.042,.045,'Intervals use 24,000 paired resamples of publication dates with a 95% family target across nine tests. Five contrasts shown.',10.3,light)
fig.savefig(P/'joss.png',dpi=165)
