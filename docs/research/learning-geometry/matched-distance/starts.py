"""Run from any directory with NumPy and Matplotlib to reproduce the controls figure."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
root=Path(__file__).parent
data=json.loads((root/'starts.json').read_text())
raw=json.loads((root/'results.json').read_text())
for n,row in raw.items():
    m=data['mask'][n]
    assert all(a==m['old'] and b==m['strict'] for a,_,_,b in row['counts'])
    assert all(m[str(i)+str(j)]==0 for i in range(3) for j in range(8711,8714))
x=np.asarray(data['slopes'])
assert x.shape==(9,3,2,2,5) and np.isfinite(x).all()
x=x.mean(axis=3)
swap=x[:,:,:,0]
control=x[:,:,:,1:].mean(axis=3)
diff=swap[:,:,1]-swap[:,:,0]
adj=diff-(control[:,:,1]-control[:,:,0])
np.testing.assert_array_equal((diff>0).sum(0),[8,8,8])
np.testing.assert_array_equal((adj>0).sum(0),[8,7,7])
np.testing.assert_allclose(diff.mean(0),[.057720,.070361,.067350],atol=1e-6)
np.testing.assert_allclose(adj.mean(0),[.058767,.075735,.075773],atol=1e-6)
print('dot and radial',swap.mean(0),'control',control.mean(0))
fig,axes=plt.subplots(1,3,figsize=(11.5,5.1),sharey=True)
for i,(ax,n) in enumerate(zip(axes,['C4','arXiv','PubMed'])):
    ax.axvline(0,color='#33485c',lw=1)
    ax.set_title(n,weight='bold',pad=10)
    for j,(a,b) in enumerate(zip(diff[:,i],adj[:,i])):
        ax.plot([a,b],[j,j],lw=2.5,color='#a8b3be')
        ax.scatter(b,j,s=75,color='#bb521c',marker='|',linewidths=2.8,zorder=3)
        ax.scatter(a,j,s=36,color='#00766e',zorder=4)
        if a*b<0: ax.axhspan(j-.4,j+.4,color='#fff0cd',zorder=-2)
    ax.set(xlim=(-.105,.29),ylim=(8.6,-.6),yticks=range(9),yticklabels=range(12001,12010),xticks=[-.1,0,.1,.2])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis='y',alpha=.16)
axes[0].set_ylabel('Paired initialization')
fig.subplots_adjust(left=.09,right=.99,bottom=.15,top=.74,wspace=.14)
fig.suptitle('Two seed results cross zero when the controls change',weight='bold',fontsize=17,y=.98)
fig.text(.5,.87,'●  Both signs of each control',color='#00766e',ha='right',weight='bold')
fig.text(.5,.87,'     |  Original four directions',color='#bb521c',weight='bold')
fig.supxlabel('Radial minus dot loss slope per unit Fisher distance     •     Positive values indicate greater radial sensitivity',fontsize=10,y=.025)
fig.savefig(root/'starts.png',dpi=170)
