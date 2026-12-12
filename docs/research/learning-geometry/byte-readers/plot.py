import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json,numpy as np
s=json.load(open('summary.json'))
fig,(a,b)=plt.subplots(1,2,figsize=(11.6,5.3))
fig.subplots_adjust(left=.08,right=.97,top=.74,bottom=.25,wspace=.32)
fig.text(.05,.895,'What changes when every reader sees the same repeat?',fontsize=18,weight='bold',color='#153349')
fig.text(.05,.82,'2,002 prefixes with a repeated four-byte ending. Lower cost means a better prediction of the next byte.',fontsize=11,color='#43596a')
names=['Original','Forced breaks','Free merges']
for ax in [a,b]:
 ax.grid(axis='y',color='#dbe6ed');ax.set_axisbelow(True)
 ax.tick_params(length=0,pad=6)
 for sp in ax.spines.values():sp.set_visible(False)
x=np.arange(3)
for j,(q,label,c) in enumerate(zip(['dot','radial','silu','count'],['Dot','Radial','SiLU','Counts'],['#154d77','#c25226','#118276','#79718f'])):
 a.scatter(x+(j-1.5)*.13,[s[k][q]['repeat'] for k in 'WSF'],label=label,color=c,s=56)
 if j==3:continue
 for i,k in enumerate('WSF'):
  v=s[k][q]['repeatGain'] if j!=0 else None
  if v:
   y=i+(j-1.5)*.17
   b.plot([y,y],v['interval'],color=c,lw=2)
   b.scatter(y,v['mean'],s=50,color=c)
a.set_ylabel('Bits per repeated case');a.set_title('Final next-byte cost',pad=12)
b.set_title('Bits saved relative to dot',pad=12);b.axhline(0,color='#556c7b',lw=.8)
for ax in [a,b]:
 ax.set_xticks(x,names);ax.set_xlim(-.48,2.48)
fig.legend(loc='lower center',bbox_to_anchor=(.5,.09),ncol=4,frameon=False)
fig.text(.05,.05,'Paired host and paper intervals conditional on three fits. Radial intervals adjust for six tests. SiLU intervals are descriptive.',fontsize=9.5)
fig.savefig('byte.png',dpi=125)
