import numpy as np
import matplotlib.pyplot as plt
names=['stdlib','numpy','xsum','bills','arxiv','c4','news','med']
labels=['Python','NumPy','XSum','BillSum','arXiv','C4','News','PubMed']
fig,(a,b)=plt.subplots(1,2,figsize=(12,6),sharey=True)
fig.subplots_adjust(left=.12,right=.96,top=.73,bottom=.22,wspace=.2)
ink='#192e42'
fig.text(.03,.915,'Does the training sample matter more than the attention rule?',fontsize=18,weight='bold',color=ink)
fig.text(.03,.838,'Loss differences in millinats per target. Filled circles pass the consistency and uncertainty checks.',fontsize=11,color=ink)
ys=np.arange(8)[::-1]
for ax,ls,title,labs in [(a,[0,1],'Switch news A to B',['Dot','Radial']),(b,[3,4],'Switch radial to dot',['News A','News B'])]:
 for i,(col,k) in enumerate(zip(['#126d90','#bf542a'],ls)):
  for j,(y,p) in enumerate(zip(ys,names)):
   r=np.load(p+'-scores.npz');v=r['m'][k];ok=r['passed'][k]
   yy=y+.155*(1-2*i)
   ax.plot([0,v],[yy,yy],color=col,lw=2,alpha=.65)
   ax.scatter(v,yy,s=42,color=col if ok else 'white',edgecolor=col,zorder=5,label=labs[i] if j==0 else None)
 ax.set_title(title,loc='left',weight='bold',pad=12,color=ink)
 ax.axvline(0,lw=.9,color=ink)
 ax.set_yticks(ys,labels)
 ax.grid(axis='x',alpha=.2);ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6)
 ax.legend(loc='upper center',bbox_to_anchor=(.5,-.105),ncol=2,frameon=False)
fig.text(.05,.035,'Positive favors sample A on the left and radial on the right. The horizontal scales differ. All eight panels were previously opened.',fontsize=10,color=ink)
fig.savefig('source.png',dpi=175)
