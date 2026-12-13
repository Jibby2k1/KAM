"""Plot the two separately adjusted families of paired intervals from aggregate CSVs."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

ROOT=Path(__file__).resolve().parent
data={}
for source,column in [('tangent','test'),('external','swap')]:
    with (ROOT/f'{source}-tests.csv').open() as file:
        for row in csv.DictReader(file):
            if row['step']=='128' and row['metric']=='nll':
                key=(row['panel'],row[column],row['arch'])
                data[key]=[1000*float(row[field]) for field in ('estimate','lo','hi')]

plt.rcParams.update({'font.size':11,'text.color':'#142d42','xtick.color':'#405465',
                     'axes.edgecolor':'#bdcbd1','axes.labelcolor':'#405465'})
fig,axes=plt.subplots(2,1,figsize=(9,7.9))
fig.subplots_adjust(left=.253,right=.939,top=.805,bottom=.136,hspace=.82)
fig.text(.035,.95,'How strongly does a decoder rely on its scoring rule?',weight='bold',size=17)
colors=['#076981','#b74a23']
labels=['Dot moving toward radial','Radial moving toward dot']
handles=[Line2D([0],[0],marker=m,color=c,label=text,lw=2) for m,c,text in zip('os',colors,labels)]
fig.legend(handles=handles,ncol=2,frameon=False,loc='upper left',bbox_to_anchor=(.025,.937))
def draw(ax,title,rows,xlim,step,xlabel):
    ax.set_title(title,loc='left',weight='bold',fontsize=13,pad=11)
    ax.spines[['top','left','right']].set_visible(False)
    ax.set_xlim(*xlim)
    ax.set_ylim(-.5,1.5)
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.grid(axis='x',lw=.65,color='#e1e8eb')
    ax.axvline(0,color='#233947',lw=1.2)
    ax.axhline(.5,color='#e1e8eb',lw=.6)
    ax.set_yticks([1,0],[r[0] for r in rows],weight='bold')
    ax.tick_params(axis='y',length=0,pad=12)
    ax.set_xlabel(xlabel,labelpad=5)
    for j,(_,panel,contrast) in enumerate(rows):
        for k,arch in enumerate(['dot','radial']):
            value,lo,hi=data[panel,contrast,arch]
            y=1-j+.195*(1-2*k)
            ax.errorbar(value,y,xerr=[[value-lo],[hi-value]],fmt='os'[k],color=colors[k],capsize=4,lw=2,ms=7)
            ax.annotate(f'{value:+.2f}'.replace('-','−'),(value,y),xytext=(0,8),textcoords='offset points',
                        ha='center',color=colors[k],weight='bold',fontsize=10)
draw(axes[0],'A   Initial slope toward the other rule',
     [('Software manuals','manuals','slope'),('Research projects','projects','slope')],
     (-15,15),5,'Millinats per target per unit of movement   ·   Negative favors a small move')
draw(axes[1],'B   Loss change after a complete swap',
     [('Books','books','both'),('Research abstracts','articles','both')],
     (-5,35),5,'Millinats per target   ·   Positive favors the trained rule')
fig.text(.035,.045,'Bars show paired 95% intervals adjusted for 160 tests in A and 324 in B.',fontsize=10)
fig.text(.035,.019,'Same fitted decoders at update 128. The panels measure different quantities on different sources.',fontsize=10)
fig.savefig(ROOT/'rule-transfer.png',dpi=190,facecolor='white')
