"""Descriptive scale slices. Run beside mean_grids.npz with NumPy and Matplotlib."""
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
P=Path(__file__).resolve().parent
data=np.load(P/'mean_grids.npz')
s,y=data['s'],data['y']
truth=np.broadcast_to(y[:,None]+.6,(len(y),len(s)))
ink='#162f43'
mpl.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#b5c3ce','xtick.color':ink,'ytick.color':ink})
fig,axes=plt.subplots(4,4,figsize=(12,8))
fig.subplots_adjust(top=.814,bottom=.144,hspace=.21,wspace=.09,left=.135,right=.9)
for i,(key,label) in enumerate([('sgd_query','SGD\nOrdinary'),('sgd_temper','SGD\nRevised'),('adam_query','Adam\nOrdinary'),('adam_temper','Adam\nRevised')]):
    for j,z in enumerate([*data[key],truth]):
        a=axes[i,j]
        im=a.pcolormesh(np.log2(s),y,np.ma.masked_where(abs(y[:,None])+np.zeros_like(z)<.499,z),
                       cmap='RdBu_r',vmin=-2.2,vmax=2.2,shading='nearest')
        a.set_facecolor('#f1f4f6')
        for scale in (-1,0,1):a.axvline(scale,color='#253c49',lw=.7,ls='--',alpha=.62)
        if j==0:a.set_ylabel(label,rotation=0,ha='right',va='center',labelpad=18,weight='bold',fontsize=11)
        if not i:a.set_title(['128 updates','512 updates','1,536 updates','True log odds'][j],fontweight='bold',fontsize=12,pad=10)
        if i==3:a.set_xticks(range(-3,4),['⅛','¼','½','1','2','4','8'])
        else:a.set_xticks([])
        if j==0:a.set_yticks([-1.5,-.5,.5,1.5])
        else:a.set_yticks([])
        a.tick_params(length=0,pad=4)
fig.colorbar(im,cax=fig.add_axes([.92,.148,.014,.66]),extend='both',label='Mean log odds')
fig.text(.04,.94,'How the scores change when the same example is rescaled',size=17,weight='bold')
fig.text(.04,.885,'Each row of pixels holds the true probability fixed. A scale-invariant query would show a constant color across that row.',size=11)
fig.text(.513,.077,'Scale factor s  ·  dashed lines mark the three training scales',ha='center',size=11)
fig.text(.04,.024,'Inputs are (s, y/s, 1). The vertical axis gives the original y. Blank bands exclude untrained magnitudes. Means cover 512 streams.',size=10)
fig.savefig(P/'surfaces.png',dpi=150)
