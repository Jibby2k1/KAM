from pathlib import Path
import matplotlib.pyplot as plt
import csv
def read(k):return list(csv.DictReader(Path(k+'.csv').read_text().splitlines()))
rows=[r for r in read('primary-summary') if r['arm']=='O']
parts=[r for r in read('components') if r['arm']=='O']
ink='#172f48';orange='#bb502f';teal='#04746e'
fig,(a,b)=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
fig.subplots_adjust(left=.13,right=.97,wspace=.15,top=.70,bottom=.23)
fig.text(.04,.895,'Which predictions are worth combining?',fontsize=18,weight='bold',color=ink)
fig.text(.04,.80,'Paired nonlinear queries   /   150 predictions per window   /   16 starts',color=ink,fontsize=11)
for ax,title in [(a,'Final weight on the learned branch'),(b,'Savings from combining predictions')]:
 ax.spines[:].set_visible(False);ax.tick_params(length=0,colors=ink)
 ax.set_ylim(3.55,-.55);ax.set_title(title,loc='left',color=ink,fontsize=11,weight='bold',pad=10)
 ax.set_axisbelow(True);ax.grid(axis='x',color='#dfe5ec')
a.set_yticks(range(4),['Europe PMC','Kubernetes','Reuters','BillSum'])
a.set_xlim(0,100);a.axvline(50,color=ink,lw=1);a.set_xlabel('Percent  ·  initial weight 50%',labelpad=9)
for i,(r,p) in enumerate(zip(rows,parts)):
 x,l,h=[100*float(r[k]) for k in ['posterior','q10','q90']]
 a.hlines(i,l,h,color=teal,lw=2);a.plot(x,i,'o',color=teal,ms=7)
 for j,(k,c,label) in enumerate([('diversity_switch',orange,'On/off'),('diversity_pair',teal,'Two starts')]):
  v=1000*float(p[k]);y=i+(j-.5)*.32
  b.barh(y,v,height=.23,color=c,label=label if not i else None)
  b.text(v+.45,y,f'{v:.1f}',va='center',color=ink,fontsize=9)
b.set_xlim(0,48);b.set_xlabel('Millinats per token vs mean member loss',labelpad=9)
fig.text(.065,.04,'Mean and 10th–90th percentiles across windows and starts',fontsize=9,color=ink)
b.legend(loc='upper center',bbox_to_anchor=(.5,-.30),ncol=2,frameon=False)
fig.savefig('trust.png',dpi=150)
