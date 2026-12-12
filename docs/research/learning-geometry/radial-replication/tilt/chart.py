import matplotlib.pyplot as plt
import numpy as np
fig,axes=plt.subplots(1,2,figsize=(12,5.8))
ink='#172e42'
fig.subplots_adjust(left=.115,right=.97,top=.72,bottom=.25,wspace=.36)
fig.text(.03,.905,'What survives the move to a new collection?',fontsize=20,color=ink,weight='bold')
fig.text(.03,.824,'Mean gain in millinats per target. Positive values indicate lower loss after correction.',fontsize=12,color=ink)
labels=['SciPy','SymPy','pandas docs']
for j,p in enumerate(['scipy','sympy','pandas']):
 r=np.load(p+'-agg.npz');v=r['fits'].mean((0,1,2))
 for k in range(2):
  y=(2-j)*2.6+1-k
  col=['#147997','#c14b22'][k]
  base,fixed,tuned,mix,outside,align,kl=v[k,:7]*1000
  gain=base-tuned
  for i,a in enumerate(axes):
   a.axhline(y,color='#eaeff1',lw=1,zorder=0)
  axes[0].plot([base-fixed,gain],[y,y],color=col,lw=2)
  axes[0].scatter(base-fixed,y,facecolor='white',edgecolor=col,s=50,zorder=3)
  axes[0].scatter(gain,y,color=col,s=52,zorder=4)
  axes[1].barh(y,align,height=.52,color=col,alpha=.32)
  axes[1].barh(y,gain,height=.52,color=col)
  axes[1].text(max(0,align)+5,y,f'{gain:.1f}',va='center',fontsize=9,color=ink)
for a,title in zip(axes,['Fixed versus learned strength','Alignment minus KL cost']):
 a.set_yticks([5.7,3.1,.5],labels)
 a.set_title(title,loc='left',weight='bold',color=ink,pad=12)
 a.axvline(0,color=ink,lw=.8);a.spines[:].set_visible(False);a.tick_params(length=0,pad=5)
 a.margins(x=.18,y=.12)
fig.text(.03,.115,'Blue = dot      Orange = radial',color=ink,weight='bold',fontsize=11)
fig.text(.03,.055,'Left    Open circles use strength one. Filled circles use the development fit.     Right    Pale segments show the KL cost.',color=ink,fontsize=10)
fig.savefig('calibration.png',dpi=175)
