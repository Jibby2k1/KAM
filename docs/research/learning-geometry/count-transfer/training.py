"""Plot the four observed perplexities under each training objective."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
with (root/'jointtrain-scores.csv').open() as f:
    rows={(r['model'],r['arm']):r for r in csv.DictReader(f) if r['source']=='articles'}
fig,axes=plt.subplots(1,2,figsize=(11,5.3))
fig.subplots_adjust(top=.73,bottom=.21,left=.17,right=.97,wspace=.18)
ink='#203554'
fig.text(.04,.905,'Which training objective helped?',size=21,color=ink,weight='bold')
fig.text(.04,.83,'Perplexity on 256 development abstracts    /    Lower is better',size=12,color=ink)
for j,(ax,m) in enumerate(zip(axes,['dot','radial'])):
    ax.set_title(m.capitalize()+' attention',loc='left',fontsize=14,color=ink)
    for y,arm in enumerate('MSH'):
        r=rows[m,arm]
        a,b=float(r['ppl']),float(r['mix_ppl'])
        ax.plot([a,b],[y,y],lw=3,color='#adbaca')
        for x,c,d in [(a,'#914426',1),(b,'#007266',-1)]:
            ax.scatter(x,y,color=c,s=75,zorder=3)
            ax.annotate(f'{x:.1f}',(x,y),xytext=(8*d,0),textcoords='offset points',ha='left' if d>0 else 'right',va='center',fontsize=10,color=c)
    ax.set_yticks([0,1,2],['Mixture likelihood','Soft targets','Hard labels'] if j==0 else ['']*3)
    ax.set_xlim(145,240)
    ax.set_xticks([160,180,200,220])
    ax.set_ylim(-.5,2.5)
    ax.grid(axis='x',color='#e6ebed')
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,labelcolor=ink,labelsize=11)
fig.text(.04,.061,'●  With count table',color='#007266',fontsize=11)
fig.text(.27,.061,'●  Neural model alone',color='#914426',fontsize=11)
fig.text(.56,.061,'16 paired starts    /    512 updates per model',color=ink,fontsize=11)
fig.savefig(root/'training.png',dpi=175)
