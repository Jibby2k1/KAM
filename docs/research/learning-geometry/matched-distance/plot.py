import json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
r=json.load(open('results.json'))
fig,axes=plt.subplots(1,3,figsize=(14,5.9))
fig.subplots_adjust(left=.068,right=.98,top=.71,bottom=.24,wspace=.43)
fig.text(.036,.90,'Does the direction matter when the forecast moves just as far?',fontsize=19,weight='bold',color='#19344d')
fig.text(.036,.816,'Each mark compares an encoding swap in the second query with four orthogonal controls. Higher values mean greater damage from the swap.',fontsize=10.8,color='#405867')
for ax,key,title,unit in zip(axes,['endpoint','matched','fisher'],['Same hidden displacement','Same output KL','Unit Fisher derivative'],['Excess loss (millinats / token)','Excess loss (millinats / token)','Standardized loss derivative']):
 for i,(q,c) in enumerate([('dot','#245985'),('radial','#b34d2a')]):
  x=np.arange(3)+(i-.5)*.32
  y=np.array([n[key][q]['specific']['fits'] for n in r.values()])
  for xx,v in zip(x,y):ax.scatter(xx+np.linspace(-.08,.08,9),v,color=c,s=16,alpha=.52,lw=0)
  ax.scatter(x,y.mean(1),color=c,s=170,marker='_',lw=3,label=q.capitalize())
 ax.set_xticks(range(3),['C4','arXiv','PubMed'])
 ax.set_title(title,pad=11,fontsize=12)
 ax.set_ylabel(unit);ax.set_xlim(-.48,2.48)
 ax.grid(axis='y',alpha=.14);ax.spines[['left','right','top']].set_visible(False)
 ax.tick_params(length=0,pad=6);ax.axhline(0,color='#8596a1',lw=.85)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.065),ncol=2,frameon=False)
fig.text(.036,.047,'Bars average nine paired fits. Dots show individual fits. Panels use different vertical scales. The derivative describes sensitivity to a very small change.',fontsize=10,color='#405867')
fig.savefig('distance.png',dpi=160)
