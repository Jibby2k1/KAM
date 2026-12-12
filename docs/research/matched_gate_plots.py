"""Rebuild two empirical figures from aggregate scores, with paired consistency checks."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch

root=Path(__file__).resolve().parent
plotted=root.parent/'demo'
if not plotted.is_dir():plotted=root
data=json.loads((root/'MATCHED_GATES_RESULTS.json').read_text())['panels']
swap=json.loads((root/'GATE_SWAP_RESULTS.json').read_text())['panels']
ink='#122D45';grey='#4C677C';green='#007464';blue='#275BA4';rust='#B43F1D';line='#D5E0EA'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':ink,
    'axes.labelcolor':grey,'xtick.color':grey,'ytick.color':ink,'axes.spines.top':False,
    'axes.spines.left':False,'axes.spines.bottom':False,'axes.spines.right':False})
def label(fig,x,y,text,size=12,color=ink,weight='normal',ha='left'):
    fig.text(x,y,text,fontsize=size,color=color,weight=weight,va='center',ha=ha)
def chart(fig,coords):
    ax=fig.add_axes(coords);ax.set_axisbelow(True);ax.tick_params(length=0,pad=8)
    ax.grid(axis='x',color=line,linewidth=.9);ax.axvline(0,color=grey,lw=1.25)
    return ax
for role,d in data.items():
    assert np.isclose(d['contrasts']['convex_vs_raw']['gain'],-swap[role]['all']['gains']['total']['token']['mean'])
    for k,c in d['contrasts'].items():
        a,b=k.split('_vs_')
        expected=1000*np.log(d['levels'][b]['ppl']/d['levels'][a]['ppl'])
        np.testing.assert_allclose([c['gain'],np.mean(c['seed']),c['hit']+c['miss'],c['event']+c['conditional']],expected,atol=1e-9)
        if 'winner' in c:
            lo,hi=c['simultaneous']
            winner=a if lo>0 and min(c['seed'])>=1 else b if hi<0 and max(c['seed'])<=-1 else None
            assert winner==c['winner']
p=data['pdr']
assert p['winner']=='raw' and p['sensitivity']['first']['winner'] is None
s=swap['pdr']['all']
fig=plt.figure(figsize=(13.8,7.8),facecolor='white')
label(fig,.044,.935,"The gate and the memory votes worked as a pair",24,ink,'bold')
label(fig,.044,.864,"65 cultural essays   /   95,047 next tokens   /   3 paired fits   /   gain in millinats per token",14,grey)
label(fig,.044,.764,"01    Swap one part at a time",15,blue,'bold')
label(fig,.56,.764,"02    Swap the votes at each gate",15,blue,'bold')
label(fig,.044,.706,"Each cell compares with the top left.",12,grey)
label(fig,.56,.706,"Effect of original votes instead of reweighted votes",12,grey)
for col,caption in enumerate(['Reweighted','Original votes']):
    label(fig,.263+.163*col,.614,caption,12,ink,'bold','center')
for row,gate in enumerate(['A','B']):
    y=.505-.176*row
    label(fig,.044,y+.022,('Gate A','Gate B')[row],14,ink,'bold')
    label(fig,.044,y-.023,format(s['stats']['share_'+gate]['mean'],'.1%')+' mean',11,grey)
    for col,key in enumerate([['base','component_first'],['gate_first','total']][row]):
        val=0 if key=='base' else s['gains'][key]['token']['mean']
        color=green if val>0 else rust if val<0 else ink
        bg='#DCF3EA' if val>0 else '#FCEAE2' if val<0 else '#ECF2F8'
        x=.263+.163*col
        box=FancyBboxPatch((x-.071,y-.068),.142,.136,boxstyle='round,pad=0.005,rounding_size=0.009',
            facecolor=bg,edgecolor='none',transform=fig.transFigure,zorder=-1)
        fig.patches.append(box)
        label(fig,x,y+.016,'0.00' if val==0 else f'{val:+.2f}'.replace('-','−'),20,color,'bold','center')
        label(fig,x,y-.031,[['Reference','Votes only'],['Gate only','Both']][row][col],11,color,ha='center')
ax=chart(fig,[.646,.265,.315,.346])
for j,(role,name) in enumerate([('pdr','Essays'),('diagnostic','Web'),('apnic','APNIC'),('datacite','DataCite')]):
    y=3-j
    g=swap[role]['all']['gains']
    left,right=[g[k]['token']['mean'] for k in ('component_first','component_second')]
    assert left<0<right and np.isclose(right-left,g['interaction']['token']['mean'])
    ax.plot([left,right],[y,y],color='#A1B5C5',lw=2,zorder=2)
    for m,k,c,sym in ((left,'component_first',rust,'s'),(right,'component_second',green,'o')):
        v=g[k]['token']
        ax.plot(v['ci'],[y,y],color=c,lw=3)
        ax.plot(m,y,marker=sym,color=c,ms=9,mec='white',mew=1,zorder=4)
ax.set_yticks(range(4),['DataCite','APNIC','Web','Essays']);ax.set_ylim(-.45,3.45)
ax.set_xlim(-62,62);ax.set_xticks([-50,-25,0,25,50],['−50','−25','0','+25','+50'])
label(fig,.649,.65,'■  Gate A',12,rust,'bold')
label(fig,.838,.65,'●  Gate B',12,green,'bold')
label(fig,.044,.147,"Gate A was fitted with reweighted votes. Gate B was fitted with the original votes.",13,ink,'bold')
label(fig,.044,.087,"Exploratory swaps on scored panels. Bars show paired 95% intervals by date or web host. Higher is better.",12,grey)
fig.savefig(plotted/'gate-swap.png',dpi=155);plt.close(fig)

fig=plt.figure(figsize=(13.8,7.6),facecolor='white')
label(fig,.044,.931,"Which way of reading memory transferred?",24,ink,'bold')
label(fig,.044,.858,"A frozen decoder and four 14-weight gates   /   The Public Domain Review   /   65 publication dates",14,grey)
label(fig,.044,.74,"01    Gain from using the original votes",15,blue,'bold')
label(fig,.044,.675,"Paired gain against each fitted alternative",12,grey)
ax=chart(fig,[.185,.322,.285,.297])
for i,a in enumerate(['free','lower','convex']):
    v=p['contrasts'][a+'_vs_raw']
    assert v['winner']=='raw'
    ax.plot(-np.array(v['simultaneous']),[2-i]*2,color=green,lw=3)
    ax.plot(-v['gain'],2-i,'o',color=green,ms=10)
    ax.text(8,2-i,f"{-v['gain']:+.2f}",color=green,va='center',weight='bold')
ax.set_yticks(range(3),['Reweighted mix','Floor','Free']);ax.set_ylim(-.4,2.4)
ax.set_xlim(-.3,9.6);ax.set_xticks([0,2,4,6,8])
ax.set_xlabel("Millinats per token  ·  higher is better",labelpad=8)
label(fig,.534,.74,"02    Information in the gate decision",15,blue,'bold')
label(fig,.534,.675,"Fraction of component Fisher information retained",12,grey)
for j,arm in enumerate(['free','lower','convex','raw']):
    info=p['information'][arm]
    y=.585-.087*j
    x=.704
    label(fig,.534,y,['Free','Floor','Reweighted mix','Original votes'][j],12,ink,'bold' if j==3 else 'normal')
    val=info['fisher']/info['complete']
    assert abs(val-info['retention'])<1.e-8
    for frac,c in ((1,'#E6EFF4'),(val,green if j==3 else blue)):
        fig.patches.append(plt.Rectangle((x,y-.015),.182*frac,.03,facecolor=c,edgecolor='none',transform=fig.transFigure))
    label(fig,.963,y,f'{val:.1%}',12,ink,'bold','right')
label(fig,.534,.231,"Each gate defines its own hidden choice.",12,grey)
label(fig,.044,.138,"A token fully reveals which side of the free gate it came from. That gate still predicted less accurately.",13,ink,'bold')
label(fig,.044,.076,"Bars on the left use a familywise 95% adjustment across six comparisons. Three fits stay paired within each date.",11.6,grey)
fig.savefig(plotted/'gate-transfer.png',dpi=155);plt.close(fig)
