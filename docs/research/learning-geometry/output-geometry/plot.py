import csv
import matplotlib.pyplot as plt
import numpy as np
r=list(csv.DictReader(open('span.csv')))
fig,axs=plt.subplots(1,2,figsize=(12.2,5.5),gridspec_kw={'width_ratios':[1,1.3]})
ink='#183446'
fig.subplots_adjust(left=.085,right=.96,top=.72,bottom=.24,wspace=.35)
fig.text(.036,.91,'Does the part outside the base output space help?',color=ink,size=20,weight='bold')
fig.text(.036,.83,'Scientific abstracts    /    16 starts    /    Delayed readout    /    Previously examined windows',color=ink,size=12)
for a in axs:
 a.spines[:].set_visible(False)
 a.tick_params(length=0,pad=6,labelcolor=ink)
a,b=axs
a.set_title('Reproducible squared length (%)',weight='bold',color=ink,loc='left')
a.set_xticks(range(4),['Dot 2','Dot 4','Radial 2','Radial 4'])
a.set_ylim(0,93)
a.grid(axis='y',alpha=.15)
b.set_title('Pass 4 saving (millinats per target)',weight='bold',color=ink,loc='left')
b.axvline(0,color=ink,lw=1)
b.set_yticks([3,2,1,0],['Full edit','In span','Outside','Shuffled¹'])
b.set_xlim(-48,19)
b.grid(axis='x',alpha=.15)
for j,(name,col) in enumerate([('fraction','#087b74'),('shuffled','#a8b9c4')]):
 vals=[100*float(v[name]) for v in r if v['source']=='articles']
 bars=a.bar(np.arange(4)+.185*(2*j-1),vals,width=.36,color=col,label=['Actual','Shuffled'][j])
 a.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
a.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.09))
for i,(m,c) in enumerate([('dot','#117477'),('radial','#b25125')]):
 row=next(x for x in r if x['source']=='articles' and x['pass']=='4' and x['model']==m)
 for j,k in enumerate(['full','span','remainder','matched']):
  y=3-j+.19*(1-2*i)
  v=1000*float(row[k+'_saving'])
  b.barh(y,v,height=.33,color=c,label=m if j==0 else None)
  b.text(v+(1 if v>0 else -1),y,f'{v:+.1f}',ha='left' if v>0 else 'right',va='center',color=c,size=10)
b.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.09))
fig.text(.04,.028,'¹ The shuffled remainder has the same length as the true outside edit. Positive savings favor the edit over the base.',color=ink,size=11)
fig.savefig('geometry.png',dpi=180)
