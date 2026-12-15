import matplotlib.pyplot as plt
import csv
from pathlib import Path
def read(name):return list(csv.DictReader(Path(name+'.csv').read_text().splitlines()))
ink='#1c3550';teal='#00776c';rust='#b14429'
fig,(a,b)=plt.subplots(1,2,figsize=(11.4,4.9))
fig.subplots_adjust(left=.085,right=.97,wspace=.25,top=.72,bottom=.245)
fig.text(.045,.9,'The early gradient advantage faded during training',weight='bold',fontsize=18,color=ink)
fig.text(.045,.812,'Random perpendicular queries   /   equal-length changes to 384 readout coefficients   /   16 starts',color=ink,fontsize=11)
for ax in [a,b]:
 ax.spines[:].set_visible(False);ax.set_axisbelow(True)
 ax.grid(axis='y',color='#dce4ed',lw=.8);ax.tick_params(length=0,colors=ink)
 ax.set_xticks(range(4))
a.set_title('Loss saved vs AdamW, millinats per token',loc='left',fontsize=11,color=ink,fontweight='bold')
a.axhline(0,color=ink,lw=1)
b.set_title('Alignment with the AdamW step',loc='left',fontsize=11,color=ink,fontweight='bold')
for j,(k,c,name) in enumerate([('G',rust,'Current gradient'),('M',teal,'Momentum')]):
 rows=[r for r in read('training') if r['arm']=='O'+k]
 x=[i+.11*(2*j-1) for i in range(4)]
 y,l,h=[[1000*float(r[p]) for r in rows] for p in ['gain','low','high']]
 a.errorbar(x,y,yerr=[[v-w for v,w in zip(y,l)],[w-v for v,w in zip(y,h)]],c=c,marker='os'[j],ms=6,lw=1.7,capsize=3,label=name)
 y=[float(r[['native_gradient','native_momentum'][j]]) for r in read('trajectory') if r['arm']=='ON']
 b.plot(range(4),y,marker='os'[j],c=c,lw=2)
 b.text(3.13,y[-1],f'{y[-1]:.2f}',va='center',color=c,weight='bold')
for ax in [a,b]:ax.set_xticklabels(['1–32','33–128','129–256','257–512'])
b.set_ylim(0,1.03);b.set_xlim(-.15,3.67)
a.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.15))
fig.text(.56,.118,'Cosine of update directions  ·  1 means aligned',fontsize=10,color=ink)
fig.text(.045,.035,'Intervals are 95% adjusted over training contrasts. Horizontal labels show update ranges. Loss is measured before each update.',fontsize=9,color=ink)
fig.savefig('direction.png',dpi=155)
