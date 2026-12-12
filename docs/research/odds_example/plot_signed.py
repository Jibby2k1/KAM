"""Render exact interaction reversal and frozen prediction gains."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
import numpy as np

DARK='#142f44'
GRAY='#4b647b'
BLUE='#305eae'
TEAL='#00796c'
CORAL='#af4a26'
RULE='#bdccd6'
def draw(data,path):
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
          'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':GRAY,
          'text.color':DARK,'axes.titlecolor':DARK,'xtick.color':GRAY,'ytick.color':GRAY,
          'font.family':'DejaVu Sans','font.size':12,
          'xtick.major.size':0,'ytick.major.size':0})
    fig=plt.figure(figsize=(15,7.6),facecolor='white')
    fig.text(.055,.91,'The signal is just as informative when its meaning reverses',size=23,weight='bold')
    fig.text(.055,.845,'A generated memory task. The same bit can raise or lower the chance of a hit, depending on the original odds.',size=14,color=GRAY)
    grid=fig.add_gridspec(1,3,left=.072,right=.95,top=.65,bottom=.30,wspace=.25,width_ratios=[1,1,1.55])
    for i,(key,name) in enumerate((('original','During training'),('reversal','After reversal'))):
        v=data['source'][key]
        ax=fig.add_subplot(grid[0,i])
        ax.set_title(name,loc='left',weight='bold',pad=20,size=16)
        z=np.array([-2,-1,1,2])
        x=np.arange(4)
        pos=1/(1+np.exp(-z-v['target_delta']*np.sign(z)))
        neg=1/(1+np.exp(-z+v['target_delta']*np.sign(z)))
        mid=.5*(pos+neg)
        ax.set_xlim(-.5,3.5)
        ax.set_ylim(-.035,1.035)
        ax.axvspan(-.5,1.5,facecolor='#eff3fa',zorder=-3)
        ax.axvspan(1.5,3.5,facecolor='#eaf7f3',zorder=-3)
        ax.axhline(.5,color=RULE,lw=1.3,ls=(0,(3,3)))
        ax.vlines(x,neg,pos,color=RULE,lw=4,zorder=0)
        ax.scatter(x,mid,marker='_',s=450,c=DARK,lw=2)
        ax.scatter(x,pos,marker='D',s=90,c=TEAL,zorder=3,edgecolors='white',linewidths=1.1)
        ax.scatter(x,neg,marker='o',s=110,c=BLUE,zorder=3,edgecolors='white',linewidths=1.1)
        ax.set_xticks(x,['−2','−1','+1','+2'])
        ax.set_yticks([0,.25,.50,.75,1])
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        if i:ax.set_yticklabels([])
        else:ax.set_ylabel('Chance of a memory hit',labelpad=8)
        ax.set_xlabel('Stock log odds',labelpad=8)
        ax.text(.5,-.37,f"{1000*v['conditional_information']:.2f} millinats of information",color=DARK,
                 transform=ax.transAxes,ha='center',weight='bold',fontsize=12)
    ax=fig.add_subplot(grid[0,2])
    ax.set_title('Gain from the signed product',loc='left',weight='bold',pad=20,size=16)
    ax.set_xlim(-530,230)
    ax.set_ylim(-.52,3.52)
    ax.axvline(0,color=GRAY,lw=1,zorder=0)
    ax.grid(axis='x',lw=.8,color=RULE,alpha=.6)
    ax.set_axisbelow(True)
    ax.set_yticks([])
    ax.set_xticks([-400,-200,0,200])
    ax.set_xlabel('Millinats saved per prediction',labelpad=8)
    for y,(key,title) in enumerate((('reversal','Reversal'),('null','Signal gone'),
                                    ('mixture','New mix'),('original','Training law'))):
        r=data['source'][key]
        value=1000*np.mean([q['gain'] for q in r['by_seed'].values()])
        color=TEAL if value>0 else CORAL
        ax.barh([y],[value],height=.35,color=color)
        ax.text(value+(14 if value>0 else -14),y,f"{value:+.1f}",
                ha='left' if value>0 else 'right',va='center',weight='bold',color=color,fontsize=12)
        ax.text(-18 if value>0 else 18,y,title,va='center',ha='right' if value>0 else 'left')
    ax.text(.5,-.37,'Frozen fits   •   14 weights in each head',ha='center',color=GRAY,
            transform=ax.transAxes,fontsize=12)
    handles=[Line2D([0],[0],marker=m,ls='',color=c,label=s,ms=9)
             for m,c,s in [('D',TEAL,'Bit +1'),('o',BLUE,'Bit −1'),('_',DARK,'Average over the bit')]]
    fig.legend(handles=handles,bbox_to_anchor=(.055,.04),loc='lower left',ncols=3,frameon=False,
               handletextpad=.2,columnspacing=1.6)
    fig.text(.48,.091,'Exact risks on 32 generated states, averaged over three training seeds.',color=GRAY,size=11)
    fig.text(.48,.053,'Positive values favor the product. The reversal changes only the label law.',color=GRAY,size=11)
    fig.savefig(path,dpi=135,facecolor='white')
    plt.close(fig)
