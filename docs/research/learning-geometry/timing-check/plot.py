import numpy as np
import csv
import matplotlib.pyplot as plt
r=list(csv.DictReader(open('four.csv')))
fig,axs=plt.subplots(1,2,figsize=(12,5.6),sharex=True,sharey=True)
ink='#163047'
fig.subplots_adjust(left=.13,right=.97,top=.75,bottom=.22,wspace=.14)
fig.text(.04,.91,'Does waiting for the base model still help at pass four?',size=19,color=ink,weight='bold')
fig.text(.04,.83,'Savings over the unmodified model in millinats per target   /   Positive is better   /   16 starts',size=12,color=ink)
for i,m in enumerate(['dot','radial']):
 a=axs[i]
 a.set_title(m.title(),color=ink,weight='bold')
 a.axvline(0,color=ink,lw=1)
 a.set_yticks([3,2,1,0],['Reuters','BillSum','Books','Abstracts'])
 a.tick_params(length=0,pad=8,labelcolor=ink)
 a.spines[:].set_visible(False)
 for j,(arm,label,col) in enumerate([('online','Online','#6a798c'),('final','Delay final pass','#ba481a'),('each','Delay every pass','#00786d')]):
  vals=np.array([1000*next(float(v['saving']) for v in r if (v['source'],v['model'],v['arm'])==(k,m,arm)) for k in ['wire','bill','books','articles']])
  a.barh(np.arange(3,-1,-1)+.22*(1-j),vals,height=.185,label=label,color=col)
 a.grid(axis='x',alpha=.15)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.057))
fig.text(.5,.024,'All readouts receive the same 512 updates. Delayed fitting requires replay. Only abstracts have prespecified tests.',ha='center',color=ink,size=10)
fig.savefig('four.png',dpi=180)
