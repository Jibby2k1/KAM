from pathlib import Path
import numpy as np,matplotlib.pyplot as plt,json
from matplotlib.colors import LinearSegmentedColormap
from rings import *
d=np.load('fits.npz');m=np.load('mechanism.npz');e=np.load('eval.npz')
X=d['X'][0];path=d['path']
ink='#183553';teal='#00736b';rust='#b74714'
cmap=LinearSegmentedColormap.from_list('prob',['#155382','#97c5db','#fcfbf4','#f4b079','#a1380d'])
fig,ax=plt.subplots(1,4,figsize=(13,4.4))
fig.subplots_adjust(left=.02,right=.98,bottom=.24,top=.78,wspace=.07)
fig.suptitle('When angle looks predictive, what does each model learn?',x=.03,ha='left',fontsize=18,color=ink,weight='bold')
g=np.linspace(-1.44,1.44,241)
x,y=np.meshgrid(g,g)
phi=np.stack([x*0+1,x,y,2*(x*x+y*y-1),x*x-y*y,2*x*y],-1)
t=np.linspace(0,2*np.pi,361)
for i,a in enumerate(ax):
 for r0 in [.5,1.5]:
  a.plot(np.sqrt(r0)*np.cos(t),np.sqrt(r0)*np.sin(t),color=ink,alpha=.36,lw=.85,ls=':')
 if i==0:
  a.scatter(X[:,1],X[:,2],s=18,c=d['y'][0],cmap=cmap,edgecolor='white',linewidth=.35)
  a.set_title('Training examples',weight='bold')
 else:
  k=[1,3,4][i-1]
  z=phi@path[5,k,0,0]
  a.imshow(sigmoid(z),extent=(-1.44,1.44,-1.44,1.44),origin='lower',cmap=cmap,vmin=0,vmax=1)
  a.contour(x,y,z,[0],colors=[ink],linewidths=2)
  a.set_title(['Adam','Whitening','Fisher'][i-1],weight='bold')
 a.plot(np.cos(t),np.sin(t),color='#11634e',lw=1.8,ls='--')
 a.set(xlim=(-1.44,1.44),ylim=(-1.44,1.44),aspect='equal');a.axis('off')
fig.text(.03,.14,'Blue predicts the inner class. Orange predicts the outer class. Dark outlines mark equal odds. The dashed circle is the true boundary.',color=ink,fontsize=11)
fig.text(.03,.068,'First paired run at update 32. The labels flip with 10% probability. Away from the two training rings, the maps show extrapolation.',color=ink,fontsize=10)
fig.savefig('geometry.png',dpi=165)
fig,ax=plt.subplots(1,2,figsize=(11,4.5))
fig.subplots_adjust(left=.09,right=.97,top=.74,bottom=.20,wspace=.4)
fig.suptitle('Fisher fits the noisy labels faster. The cost appears off the training angles.',x=.03,ha='left',fontsize=15,color=ink,weight='bold')
a,b=ax
for i,(c,n) in enumerate([(teal,'Whitening'),(rust,'Fisher')]):
 a.plot(steps,m['samplecost'][steps,i].mean(1),color=c,ls='--')
 a.plot(steps,e['metric'][2,:,3+i,0,:,0].mean(1),color=c,label=n,lw=2.4)
a.legend(frameon=False)
a.set(xlabel='Update',ylabel='Mean log loss (nats)',xticks=[0,32,64,96,128])
a.set_title('Reversed angles (solid) and train (dashed)',loc='left',fontsize=10,weight='bold')
for i,key in enumerate(['sample232','sample2match','oracle232','oracle2match']):
 a0=m[key][0]
 z=(a0[1]-a0[0])*1000
 b.barh(i,z.mean(),color=rust if z.mean()>0 else teal,height=.45)
 b.text(max(0,z.mean())+1.7,i,f'{z.mean():+.3f}',va='center')
b.axvline(0,color=ink,lw=1)
b.set(yticks=range(4),yticklabels=['Noisy, step 32','Noisy, matched','Exact, step 32','Exact, matched'],ylim=(3.65,-.65),xlim=(-8,85),xlabel='Fisher minus whitening (millinats)')
b.set_title('Cost when angle reverses',loc='left',fontsize=10,weight='bold')
for a in ax:a.spines[['top','right']].set_visible(False)
fig.text(.09,.045,'Means over 128 paired runs. Matched compares the first time each method reaches the same training loss.',fontsize=10,color=ink)
fig.savefig('cost.png',dpi=165)
