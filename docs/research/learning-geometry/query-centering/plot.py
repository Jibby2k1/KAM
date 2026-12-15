import matplotlib.pyplot as plt
from pathlib import Path
import csv
def read(f):return list(csv.DictReader(Path(f+'.csv').read_text().splitlines()))
g=read('gates');t=read('trajectory')
ink='#162f4c';colors=['#08766c','#ab451d','#62659b']
fig,(a,b)=plt.subplots(1,2,figsize=(11.6,4.85),gridspec_kw={'width_ratios':[1.15,1]})
fig.subplots_adjust(left=.07,right=.975,wspace=.38,top=.735,bottom=.235)
fig.text(.04,.9,'Centering changed how the query learned to combine features',color=ink,fontsize=17,weight='bold')
fig.text(.04,.817,'Random perpendicular initialization  /  16 training starts  /  512 updates',color=ink,fontsize=11)
for ax in [a,b]:
 ax.spines[:].set_visible(False);ax.tick_params(length=0,labelsize=10,colors=ink)
 ax.set_axisbelow(True);ax.grid(axis='y' if ax==a else 'x',color='#e1e8ed')
a.set_title('Coefficient energy in the sum direction',loc='left',fontsize=11,weight='bold',color=ink)
b.set_title('Loss saved by centering vs original',loc='left',fontsize=11,weight='bold',color=ink)
for j,(k,name) in enumerate(zip('NCH',['Original','Centered','Reflected'])):
 for block in ['1','2']:
  y=[100*float(r['share']) for r in t if r['arm']=='O'+k and r['block']==block]
  a.plot(range(5),y,c=colors[j],marker='o' if block=='1' else 's',ms=4,ls='-' if block=='1' else '--',lw=2,label=name if block=='1' else None)
a.set_xticks(range(5),['1','32','128','256','512']);a.set_yticks([50,65,80,95],['50%','65%','80%','95%']);a.set_ylim(42,100)
a.legend(frameon=False,ncol=3,bbox_to_anchor=(.5,-.12),loc='upper center',fontsize=9)
b.axvline(0,c=ink,lw=1)
for j,k in enumerate(['wire','bill','abstract','kube']):
 r,=[r for r in g if r['panel']==k and r['arm']=='OC' and r['reference']=='ON']
 x,l,h=[float(r[key])*1000 for key in ['gain','low','high']]
 b.errorbar(x,j,xerr=[[x-l],[h-x]],fmt='o',c=colors[1],lw=2,capsize=4)
b.set_yticks(range(4),['Reuters','BillSum','Europe PMC','Kubernetes']);b.set_ylim(3.5,-.5)
b.set_xlabel('Millinats per token  ·  positive helps',labelpad=10)
fig.text(.045,.045,'Solid = first block, dashed = second. Training checkpoints evenly spaced for readability. Right bars show adjusted 95% intervals.',fontsize=9,color=ink)
fig.savefig('centering.png',dpi=155)
