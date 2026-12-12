import numpy as np
import matplotlib.pyplot as plt
r=np.load('aggregate.npz')
f=r['fits'].mean((0,1,2))*1000
fig,(a,b)=plt.subplots(1,2,figsize=(12,5.2))
fig.subplots_adjust(left=.15,right=.96,bottom=.22,top=.73,wspace=.52)
blue,red,ink='#197a98','#c64a24','#162c42'
fig.text(.035,.90,'What changes when we remove the key penalty?',weight='bold',fontsize=20,color=ink)
fig.text(.035,.82,'234 Python modules   /   35,100 targets   /   9 starts, 2 orders and 2 training samples',fontsize=12,color=ink)
g=r['geom']
v=(g[...,0,:]/g[...,1,:]).mean((0,1,2)).ravel()
bars=a.barh(np.arange(6)[::-1],v,color=[blue if j>0 else red for j in v])
a.bar_label(bars,fmt='%+.2f',padding=4)
a.set_yticks(np.arange(6)[::-1],['Layer %d   Head %d'%(j//3+1,1+j%3) for j in range(6)])
a.set_title('Attention to whitespace',loc='left',weight='bold',pad=12)
a.set_xlabel('Change in log odds at frozen inputs',labelpad=10)
d=f[2,:,0]-f[1,:,0]
z=np.r_[d[[3,1,2,0]],d.sum()]
bars=b.barh(np.arange(5)[::-1],z,color=[red if j>0 else blue for j in z])
b.bar_label(bars,fmt='%+.2f',padding=4)
b.set_yticks(np.arange(5)[::-1],['Continue','Enter','Exit','Other','Total'])
b.set_title('Next-token loss',loc='left',weight='bold',pad=12)
b.set_xlabel('Change in millinats per total target',labelpad=10)
for ax,y in [(a,v),(b,z)]:
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,pad=5)
 ax.axvline(0,lw=.8,color=ink)
 ax.set_xlim(min(0,y.min())-.24*np.ptp(y),max(0,y.max())+.24*np.ptp(y))
fig.text(.035,.042,'Left   Positive means more attention to whitespace.      Right   Negative means better prediction with the penalty removed.',color=ink,fontsize=10)
fig.savefig('penalty.png',dpi=180)
