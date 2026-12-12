import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
r=np.load('aggregate.npz')
c=np.diff(r['cost'].mean((1,2)),axis=1)[:,0]*1000
g=np.diff(r['means'],axis=2)[:,:,0,0]
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.3))
ink='#152a40';colors=['#24759a','#ca5a31','#18283a']
fig.subplots_adjust(left=.145,bottom=.23,top=.71,right=.97,wspace=.37)
fig.text(.025,.895,'Where does radial attention lose on bills?',fontsize=21,weight='bold',color=ink)
fig.text(.025,.817,'Radial minus dot loss in millinats per target. Positive values favor dot. Each training sample mixes news and PubMed.',fontsize=11,color=ink)
for ax1,title in zip((ax,bx),['Contribution to the full gap','Gap on the same following text']):
 ax1.set_title(title,loc='left',fontsize=14,pad=13,weight='bold',color=ink)
 ax1.axvline(0,color=ink,lw=.9)
 ax1.spines[:].set_visible(False)
 ax1.grid(axis='x',alpha=.2);ax1.tick_params(length=0,pad=7,labelcolor=ink)
 ax1.xaxis.set_major_locator(MaxNLocator(5))
for k,(a,b) in enumerate([(c[0],g[0].mean(0)),(c[1],g[1].mean(0)),(c.mean(0),g.mean((0,1)))]):
 for axis,v in [(ax,np.r_[a[:2].sum(),a[2:].sum(),a.sum()]),(bx,b)]:
  bars=axis.barh(np.array([2,1,0])+.215*(1-k),v,height=.182,color=colors[k],label=['Sample A','Sample B','Mean'][k])
  axis.bar_label(bars,fmt='%+.2f',padding=4,fontsize=9,color=colors[k])
ax.set_yticks([2,1,0],['Whitespace','Other targets','Total']);ax.set_xlim(-24,94)
bx.set_yticks([2,1,0],['Original','All spaces','Rotated']);bx.set_xlim(-42,56)
fig.legend(*ax.get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.015,.067),frameon=False,ncol=3)
fig.text(.025,.038,'Left    228,300 targets in 1,522 bills.      Right    15,725 non-whitespace targets in 1,346 bills, weighted equally by bill.',fontsize=10,color=ink)
fig.savefig('layout.png',dpi=180)
