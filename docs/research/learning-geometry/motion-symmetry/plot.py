import csv,numpy as np,matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from motion import load,encode
raw,ids=load('train');x=encode(raw,np.load('motionfit.npz')['edges'])
joint=np.mean([np.bincount((16*x[ids==i,:-1]+x[ids==i,1:]).flatten(),minlength=256).reshape(16,16)/x[ids==i,:-1].size for i in np.unique(ids)],0)
H=joint/joint.sum(1,keepdims=True)
offset=(np.arange(16)[None,:]-np.arange(16)[:,None])%16
D=np.bincount(offset.flatten(),weights=joint.flatten())[offset]
np.savetxt('transition.csv',H,delimiter=',',fmt='%.10g')
np.savetxt('displacement.csv',D,delimiter=',',fmt='%.10g')
rows=list(csv.DictReader(open('geometry.csv')))
fig,axes=plt.subplots(1,3,figsize=(13.6,5),gridspec_kw={'width_ratios':[1,1,1.18]})
for ax,m,title in zip(axes,[H,D],['A   Observed transitions','B   After cyclic averaging']):
 im=ax.imshow(m,origin='lower',cmap='magma',norm=PowerNorm(.6,vmin=0,vmax=max(H.max(),D.max())))
 ax.set_xticks([0,5,10,15]);ax.set_yticks([0,5,10,15]);ax.set_xlabel('Next bin');ax.set_ylabel('Current bin')
 ax.set_title(title,weight='bold',loc='left',pad=10)
ax=axes[2]
for name,color,label in [('plain','#185898','Original'),('mirror','#00826f','Reversed'),('cyclic','#c44a23','Cyclic')]:
 v=np.array([[float(r[k]) for k in ['nll','cycleTV','mirrorTV']] for r in rows if r['arm']==name]).reshape(3,3,3)
 print(name,np.exp(v[:,-1,0].mean()),v[:,-1].mean(0))
 for a in v:ax.plot([0,1,2],np.exp(a[:,0]),color=color,alpha=.25)
 ax.plot([0,1,2],np.exp(v[:,:,0].mean(0)),color=color,lw=2.4,marker='o',label=label)
ax.set_xticks([0,1,2],[0,32,128]);ax.set_xlabel('Update (uneven intervals)');ax.set_ylabel('Held-out perplexity');ax.grid(axis='y',alpha=.3)
ax.set_title('C   Learning on motion data',weight='bold',loc='left',pad=10)
ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False)
fig.subplots_adjust(left=.06,right=.975,bottom=.22,top=.78,wspace=.35)
fig.text(.04,.9,'When the starting point matters',weight='bold',size=20,color='#172f43')
fig.text(.04,.035,'Brighter cells mean a more probable next bin. Both heatmaps use the same scale. Lines show three paired fits per training rule. Lower perplexity is better.',size=10)
fig.savefig('motion.png',dpi=155)
