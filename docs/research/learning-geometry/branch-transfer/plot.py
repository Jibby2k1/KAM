import csv
from pathlib import Path
import matplotlib.pyplot as plt
rows=list(csv.DictReader(Path('gates.csv').read_text().splitlines()))
ink='#203550';green='#077569';red='#be4f2c'
fig,axs=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
fig.subplots_adjust(left=.13,right=.97,wspace=.13,top=.71,bottom=.25)
fig.text(.04,.895,'The same query branches help on one source and hurt on another',color=ink,fontsize=16,weight='bold')
fig.text(.04,.808,'Loss saved by restoring the trained branches  /  millinats per token  /  positive helps',color=ink,fontsize=11)
for ax,title,keys,labels in zip(axs,['Both branches together','Nonlinear model by block'],[['O_joint','L_joint'],['O_first','O_second']],[['Nonlinear','Linear control'],['First block','Second block']]):
 ax.set_title(title,loc='left',weight='bold',fontsize=11,color=ink)
 ax.spines[:].set_visible(False);ax.set_ylim(3.5,-.5);ax.axhspan(1.5,3.5,color='#eff4f8')
 ax.set_yticks(range(4),['Reuters','BillSum','Europe PMC','Kubernetes'])
 ax.set_xlim(-6.25,8.25);ax.axvline(0,color=ink,lw=1);ax.tick_params(length=0,colors=ink)
 for i,name in enumerate(['wire','bill','abstract','kube']):
  for j,key in enumerate(keys):
   r,=[q for q in rows if q['test']==key and q['panel']==name]
   x,l,h=[float(r[k])*1000 for k in ['gain','low','high']]
   ax.errorbar(x,i+(j-.5)*.32,xerr=[[x-l],[h-x]],color=[green,red][j],fmt='os'[j],capsize=3,label=labels[j] if not i else None)
 ax.legend(loc='upper center',bbox_to_anchor=(.5,-.1),frameon=False,ncol=2)
fig.text(.04,.033,'16 starts · adjusted 95% intervals · block contributions average both orders of restoration',color=ink,fontsize=9)
fig.savefig('layers.png',dpi=160)
