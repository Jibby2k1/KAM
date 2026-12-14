import numpy as np,csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
data=list(csv.DictReader(open('summary.csv')))
navy='#152b42';blue='#17668a';green='#008578';rust='#bd4a2d';gray='#637180'
plt.rcParams.update({'font.size':11,'text.color':navy,'axes.labelcolor':navy,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,ax=plt.subplots(1,2,figsize=(11,5.45))
fig.subplots_adjust(left=.085,right=.975,bottom=.22,top=.72,wspace=.22)
fig.text(.047,.9,'The signal changed direction. Its strength did not transfer.',weight='bold',fontsize=18)
fig.text(.047,.826,'Jointly trained helper  /  predicting whether the next token is new to the prefix',color=gray,fontsize=13)
for i,(label,title) in enumerate(zip(['abstract','books'],['128 abstract windows','256 book windows'])):
 a=ax[i];rows=[r for r in data if r['source']==label and r['arm']=='R']
 def field(k):return np.array([float(r[k]) for r in rows])
 x=field('step')
 a.set_title(title,loc='left',pad=11)
 a.grid(axis='y',color='#e3e9eb')
 a.axhline(0,color=navy,lw=1)
 for k,c,txt in [('raw',blue,'Original strength'),('scaled',green if i==0 else rust,'Abstract-fitted strength')]:
  y=field(k)
  a.plot(x,y,'o-',ms=6,color=c,lw=2.6,label=txt)
  a.fill_between(x,field(k+'_lo'),field(k+'_hi'),color=c,alpha=.13)
  a.text(531,y[-1],f'{y[-1]:+.1f}',va='center',weight='bold',color=c)
 a.set(xlim=(110,635),ylim=(-15,40),xticks=x,yticks=range(-10,41,10),xlabel='Training updates')
 a.legend(loc='upper left',frameon=False,fontsize=10)
 a.tick_params(length=0,pad=6)
ax[0].set_ylabel('Millinats saved per target')
fig.text(.045,.045,'Above zero beats position alone. Shading shows pointwise 95% intervals across starts and windows. Both panels were previously opened.',fontsize=10,color=gray)
fig.savefig('paths.png',dpi=180)
