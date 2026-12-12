"""Paired, source-specific comparisons of the synthetic sign rule on natural text."""
from pathlib import Path
import json
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

COLORS=['#06766b','#31599f','#a3471d']
INK='#142f44'
GRAY='#4b647b'
RULE='#cad8e1'
NAMES={'diagnostic':'Web diagnostic','apnic':'APNIC','datacite':'DataCite'}

def render(data,path):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,
        'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
        'axes.labelcolor':GRAY,'xtick.color':GRAY,'ytick.color':GRAY,'text.color':INK,
        'axes.titlecolor':INK,'xtick.major.size':0,'ytick.major.size':0})
    fig=plt.figure(figsize=(15,7.1),facecolor='white')
    fig.text(.055,.91,'Does the signed product help on real text?',size=23,weight='bold')
    fig.text(.055,.843,'Freeze the decoder. Replace a feature in the 14-weight head or add the interaction as a fifteenth weight.',size=13.5,color=GRAY)
    layout=fig.add_gridspec(1,2,left=.163,right=.95,top=.66,bottom=.285,wspace=.34,width_ratios=(1,1))
    ax,bx=(fig.add_subplot(layout[0,i]) for i in range(2))
    ax.set_title('Replace native odds with the product',loc='center',weight='bold',fontsize=14,pad=18)
    bx.set_title('Keep native odds and add the product',loc='center',weight='bold',fontsize=14,pad=18)
    for panel,target in ((ax,'product'),(bx,'both')):
        panel.set_ylim(-.6,2.6)
        panel.set_yticks([2,1,0],list(NAMES.values()) if panel==ax else [])
        panel.axvline(0,color=INK,lw=1.2,zorder=0)
        panel.grid(axis='x',color=RULE,alpha=.6)
        panel.set_axisbelow(True)
        panel.xaxis.set_major_locator(MaxNLocator(nbins=5))
        values=[]
        for y,(src,name) in enumerate(NAMES.items()):
            s=data['scores'][src]
            for row,(key,color,marker) in enumerate([('additive',COLORS[0],'D'),
                  ('sham' if panel==ax else 'both_sham',COLORS[1],'s')]):
                summary=s[target+'_over'][key]
                lo,hi=[v*1000 for v in summary['interval']]
                point=summary['mean']*1000
                values.extend([lo,hi,point])
                h=2-y+.16-.32*row
                panel.plot([lo,hi],[h,h],lw=2.5,color=color)
                panel.scatter([point],[h],marker=marker,s=95,color=color,edgecolor='white',lw=1,zorder=3)
        lower=min(0,min(values))
        upper=max(0,max(values))
        spread=max(.001,upper-lower)
        panel.set_xlim(lower-.10*spread,upper+.10*spread)
        panel.set_xlabel('Gain in millinats per token',labelpad=12)
    handles=[Line2D([0],[0],marker=m,color=c,label=s,lw=2.5,ms=7) for m,c,s in [
        ('D',COLORS[0],'Versus additive'),('s',COLORS[1],'Versus matched hash partition')]]
    fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.046,.101),frameon=False,ncols=2,fontsize=12)
    fig.text(.506,.139,'Positive favors the product. Each panel has its own scale.',size=11,color=GRAY)
    fig.text(.055,.065,'Paired 95% intervals resample hosts or publication dates across three frozen fits. All three sources have been opened before.',size=11,color=GRAY)
    fig.savefig(path,dpi=135,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    render(json.loads(Path(sys.argv[1]).read_text()),sys.argv[2])
