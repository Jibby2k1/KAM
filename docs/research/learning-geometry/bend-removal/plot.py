import matplotlib.pyplot as p,numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
a=np.genfromtxt('cells.csv',delimiter=',',skip_header=1)
fig,axes=p.subplots(1,2,figsize=(9,4.8))
fig.subplots_adjust(left=.09,right=.97,bottom=.18,top=.75,wspace=.25)
fig.text(.05,.91,'What did the learned bends buy?',weight='bold',size=20,color='#152e43')
fig.text(.05,.828,'Savings in millinats per prediction    /    teal improves    /    rust worsens',size=12,color='#465665')
for j,(ax,x,title) in enumerate(zip(axes,[(a[:,2]-a[:,3]),(a[:,3]-a[:,4])],['Train spline instead of dot','Remove bends after training'])):
 z=x.reshape(3,3)*1000
 ax.imshow(z,vmin=-8,vmax=8,cmap=LinearSegmentedColormap.from_list('m',['#ac3619','#f6f5ee','#007368']))
 ax.set_xticks(range(3),['A','B','C']);ax.set_yticks(range(3),['A','B','C']);ax.tick_params(length=0,pad=7)
 ax.set_title(title,pad=10,weight='bold',fontsize=12)
 ax.set_xlabel('Example order');ax.set_ylabel('Starting weights')
 for (i,k),v in np.ndenumerate(z):ax.text(k,i,f'{v:+.2f}',ha='center',va='center',fontsize=14,color='white' if abs(v)>4 else '#152e43')
 for s in ax.spines.values():s.set_visible(False)
fig.text(.05,.029,'PNNL reports   •   2,031 punctuation positions   •   728 title families   •   512 updates',size=10,color='#465665')
fig.savefig('bends.png',dpi=160)
