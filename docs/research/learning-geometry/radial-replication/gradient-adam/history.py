import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc
fig,axs=plt.subplots(1,3,figsize=(12,5.4))
ink='#102f43'
fig.subplots_adjust(top=.75,left=.03,right=.97,wspace=.08,bottom=.155)
fig.text(.034,.9,'The angle shrinks. The tips stay the same distance apart.',weight='bold',color=ink,size=18)
fig.text(.034,.817,'Add the same upward vector to two arrows. The dashed line measures the absolute difference between them.',color=ink,size=11)
for ax,h in zip(axs,[1,2,4]):
 a=np.degrees(np.arctan(1/h))
 ax.set(aspect='equal',xlim=(-2.4,2.4),ylim=(-.5,4.8));ax.axis('off')
 ax.plot([0,0],[0,h],color='#c0d0d4',lw=1.5)
 ax.plot([-1,1],[h,h],lw=2,ls='--',color=ink)
 ax.text(0,h+.19,'2 units',ha='center',weight='bold',color=ink)
 for x,col in [(-1,'#006f63'),(1,'#b44821')]:
  ax.annotate('',xy=(x,h),xytext=(0,0),arrowprops=dict(color=col,lw=3,arrowstyle='-|>',mutation_scale=15))
 ax.add_patch(Arc((0,0),1.23,1.23,theta1=90-a,theta2=90+a,lw=1.3,color=ink))
 ax.text(0,-.4,f'{2*a:.1f}°',ha='center',size=13,weight='bold',color=ink)
fig.text(.034,.046,'Illustration with tips at (−1, h) and (1, h). The common height increases from 1 to 2 to 4. Real AdamW updates can also scale the two arrows differently.',size=9.6,color=ink)
fig.savefig('history.png',dpi=150)
