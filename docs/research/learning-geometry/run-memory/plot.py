import matplotlib.pyplot as plt
import csv
from pathlib import Path
rows=list(csv.DictReader(Path('information.csv').read_text().splitlines()))
tests=list(csv.DictReader(Path('decisions.csv').read_text().splitlines()))
ink='#203550';green='#077569';red='#be4f2c'
fig,(a,b)=plt.subplots(1,2,figsize=(11,5),gridspec_kw={'width_ratios':[1.3,1]})
fig.subplots_adjust(left=.215,right=.97,top=.74,bottom=.19,wspace=.15)
fig.text(.045,.91,'When does a more detailed memory pay off?',fontsize=18,weight='bold',color=ink)
fig.text(.045,.832,'All values in millinats per token. The gap between the two dots is the net saving.',color=ink,fontsize=11)
for ax in [a,b]:
 ax.set_ylim(5.55,-.65);ax.spines[:].set_visible(False)
 ax.axhspan(2.5,5.55,color='#edf3f8')
 ax.set_axisbelow(True);ax.grid(axis='x',color='#d1dce5',lw=.7)
 ax.tick_params(length=0,labelsize=10,colors=ink)
 ax.set_yticks([])
a.set_title('Hindsight gain and cost of learning',loc='left',fontsize=11,color=ink,fontweight='bold')
b.set_title('Net saving while reading',loc='left',fontsize=11,color=ink,fontweight='bold')
a.set_yticks(range(6),['Finer duration','Previous run','Previous run + duration']*2)
for i,name in enumerate(['Mathlib','BillSum']):
 a.text(-.49,1.5+i*3,name,rotation=90,transform=a.get_yaxis_transform(),va='center',color=ink,fontweight='bold')
b.axvline(0,color=ink,lw=1)
for i,r in enumerate(rows):
 x,y,z=[float(r[k])*1000 for k in ['empirical_information','extra_regret','saving']]
 q=next(t for t in tests if t['panel']==r['panel'] and t['test']==r['refinement'])
 l,h=[1000*float(q[k]) for k in ['low','high']]
 a.plot([x,y],[i,i],color='#8896a7',lw=2)
 a.scatter([x],[i],color=green,marker='o',s=46,zorder=3,label='Hindsight gain' if i==0 else None)
 a.scatter([y],[i],color=red,marker='D',s=38,zorder=3,label='Extra regret' if i==0 else None)
 b.errorbar(z,i,xerr=[[z-l],[h-z]],fmt='o',color=green if z>0 else red,capsize=3)
 b.text(z,i-.24,f'{z:+.1f}',ha='center',color=ink,fontsize=9)
a.legend(ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.1))
b.set_xlim(-23,7);a.set_xlim(0,46)
fig.text(.63,.054,'Adjusted 95% intervals · positive helps',color=ink,fontsize=9)
fig.savefig('memory.png',dpi=155)
