import csv
import matplotlib.pyplot as plt
import numpy as np
rows=list(csv.DictReader(open('components.csv')))
fig,axs=plt.subplots(2,4,figsize=(13,6.3),sharex=True,sharey='col')
ink='#162d45'
fig.subplots_adjust(left=.08,right=.978,top=.76,bottom=.15,wspace=.26,hspace=.23)
fig.text(.025,.915,'Which part of the update changes direction?',size=20,weight='bold',color=ink)
fig.text(.025,.854,'Slope at zero strength in millinats per target   /   Positive favors the edit   /   16 starts per model',size=12,color=ink)
for j,(src,name) in enumerate(zip(['wire','bill','books','articles'],['Reuters','BillSum','Books','Abstracts'])):
 for i,m in enumerate(['dot','radial']):
  a=axs[i,j]
  if not i:a.set_title(name,loc='left',color=ink,weight='bold')
  if not j:a.set_ylabel(m.title(),color=ink,weight='bold',fontsize=12)
  r=[v for v in rows if v['source']==src and v['model']==m]
  assert len(r)==4
  x=np.arange(1,5)
  a.axhline(0,color='#8293a0',lw=1)
  for k,c,l,mark in [('fixed','#b04722','Training mean','s-'),('remainder','#16877f','Remainder','o-'),('full',ink,'Sum','^--')]:
   a.plot(x,[1000*float(v[k+'_slope']) for v in r],mark,lw=2,ms=4,color=c,label=l)
  a.spines[:].set_visible(False)
  a.tick_params(length=0,pad=4,labelcolor=ink)
  a.set_xticks(x)
  a.margins(y=.14)
fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=3,loc='lower left',bbox_to_anchor=(.02,0),frameon=False)
fig.text(.48,.027,'Training passes 1–4. Vertical scales differ by source.',color=ink)
fig.savefig('components.png',dpi=180)
