import numpy as np
import matplotlib.pyplot as plt
r=np.load('domain.npz')
ink='#172f45'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'ytick.color':ink,'xtick.color':ink,'font.size':10})
fig,axs=plt.subplots(1,3,figsize=(12,5.5),sharey=True)
fig.subplots_adjust(left=.19,right=.97,top=.72,bottom=.22,wspace=.12)
fig.text(.045,.91,'Does the radial advantage travel to new text?',fontsize=19,weight='bold')
fig.text(.045,.84,'Loss saved by radial attention in millinats per token   /   Positive favors radial   /   Each start averages two orders',fontsize=11)
x=r['x'].mean((2,5))
for ax,a,b,title in zip(axs,[0,2,4],[1,3,3],['Fixed dot','Scaled dot','Scaled cosine']):
 diff=1000*(x[:,:,a]-x[:,:,b])
 for i in range(2):
  for j in range(2):
   v=diff[i,:,j];pos=3-(i*2+j)
   ax.scatter(v,pos+np.linspace(-.16,.16,9),color=['#00796b','#8157ac'][i],s=25,alpha=.55)
   ax.scatter(v.mean(),pos,color=ink,s=58,marker='D',edgecolors='white')
 ax.set_title('vs '+title,weight='bold')
 ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
 ax.axvline(0,color=ink,lw=.9);ax.margins(x=.15,y=.2)
 ax.spines[:].set_visible(False)
 ax.set_yticks([3,2,1,0],['News → arXiv','News → C4','PubMed → arXiv','PubMed → C4'])
fig.text(.045,.09,'Dots show nine paired starts. Diamonds mark means. Each panel has its own horizontal scale.',fontsize=10)
fig.text(.045,.045,'Left compares fixed scores. Middle and right give each model six learned attention scales.',fontsize=10)
fig.savefig('domain.png',dpi=175)
