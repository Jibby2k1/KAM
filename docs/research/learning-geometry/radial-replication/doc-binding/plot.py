import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator
raw=np.load('cloud.npz')['points']*1000
g=np.load('geometry.npz')['fits'].mean((0,1,2))
fig,axes=plt.subplots(1,3,figsize=(14,5.7),gridspec_kw={'width_ratios':[1,1,1.12]})
fig.subplots_adjust(left=.07,right=.975,top=.72,bottom=.265,wspace=.34)
ink='#172e42';colors=['#156e96','#c25125']
fig.text(.023,.902,'When the values swap, do both answers follow?',weight='bold',fontsize=22,color=ink)
fig.text(.023,.814,'Each point is one quartet. Only the green quadrant lets both queries rank the two assignments correctly.',fontsize=12,color=ink)
for i,(p,a) in enumerate(zip(raw,axes)):
 a.add_patch(Rectangle((0,0),9,9,color='#d4f4e5',zorder=0))
 a.scatter(p[:,0],p[:,1],c=colors[i],alpha=.09,s=5,lw=0,rasterized=True)
 a.axvline(0,c=ink,lw=.7);a.axhline(0,c=ink,lw=.7)
 a.set_xlim(-9,9);a.set_ylim(-9,9)
 a.set_xticks([-8,-4,0,4,8]);a.set_yticks([-8,-4,0,4,8])
 a.set_xlabel('Response for first name',labelpad=7)
 if not i:a.set_ylabel('Response for second name')
 a.text(4.5,6.8,f'{(p>0).all(1).mean()*100:.2f}%',ha='center',color='#12563c',weight='bold',fontsize=14)
 a.set_title(['Dot','Radial'][i],color=ink,weight='bold',loc='left',pad=12)
a=axes[2]
for i,t in enumerate(g):
 a.plot([0,128,256,512,768,1024],t[:,6]*100,'o-',color=colors[i],label=['Dot','Radial'][i],lw=2.2,ms=5)
a.set_ylim(-.3,10);a.set_xticks([0,256,512,768,1024]);a.set_yticks([0,2,4,6,8,10]);a.set_ylabel('Quartets (%)')
a.set_title('Per-query threshold ceiling',color=ink,weight='bold',loc='left',pad=12)
a.set_xlabel('Training updates',labelpad=7);a.legend(ncol=2,loc='lower left',frameon=False)
a.grid(axis='y',alpha=.16)
for a in axes:a.spines[:].set_visible(False);a.tick_params(length=0,pad=5)
outside=(abs(raw)>9).any(2).sum(1)
fig.text(.023,.112,f'Left   Signed half-changes in log odds × 1,000. Display cropped at ±9, omitting {outside[0]} dot and {outside[1]} radial points. Percentages include all 12,672 per model.',fontsize=10,color=ink)
fig.text(.023,.054,'Right   Each ceiling allows a separate hindsight threshold per name and quartet. Actual complete success was zero at every checkpoint.',fontsize=10,color=ink)
fig.savefig('binding.png',dpi=180)
