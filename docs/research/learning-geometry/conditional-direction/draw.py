import csv
import matplotlib.pyplot as plt
import numpy as np
rows=list(csv.DictReader(open('trajectory.csv')))
fig,axs=plt.subplots(2,4,figsize=(13,6.2),sharex=True,sharey='col')
ink='#19344a'
fig.subplots_adjust(left=.082,right=.982,top=.77,bottom=.16,wspace=.26,hspace=.26)
fig.text(.024,.918,'Does the update point toward the right token?',fontsize=21,color=ink,weight='bold')
fig.text(.024,.85,'Conditional readout   /   Millinats per target   /   Each point averages 16 starts on the same development windows',fontsize=12,color=ink)
for j,(src,name) in enumerate(zip(['wire','bill','books','articles'],['Reuters','BillSum','Books','Abstracts'])):
 for i,m in enumerate(['dot','radial']):
  a=axs[i,j]
  if not i:a.set_title(name,loc='left',color=ink,weight='bold')
  if not j:a.set_ylabel(m.title(),color=ink,weight='bold',fontsize=12)
  r=[v for v in rows if v['source']==src and v['arm']=='C' and v['model']==m]
  assert len(r)==4
  x=np.arange(1,5)
  d,g=[np.array([1000*float(v[k]) for v in r]) for k in ['slope','saving']]
  a.fill_between(x,d,g,color='#e8ba76',alpha=.32)
  a.axhline(0,color='#8293a0',ls='--',lw=1)
  for v,c,l in [(d,'#007f7e','Initial slope'),(g,'#9e4425','Full saving')]:
   a.plot(x,v,'o-',lw=2,ms=4,color=c,label=l)
  a.spines[:].set_visible(False)
  a.tick_params(length=0,pad=4,labelcolor=ink)
  a.set_xticks(x)
  a.margins(y=.13)
fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=2,loc='lower left',bbox_to_anchor=(.02,0),frameon=False)
fig.text(.35,.027,'Shading shows the KL cost. Each pass adds 128 updates. Vertical scales differ by source.',color=ink)
fig.savefig('tilt.png',dpi=180)
