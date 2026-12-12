import numpy as np
import matplotlib.pyplot as plt
z=np.load('positions.npz')
v=z['effects'][...,1,0]-z['effects'][...,0,0]
fig,ax=plt.subplots(1,2,figsize=(10,4.35),sharey=True,sharex=True)
fig.subplots_adjust(left=.17,right=.97,top=.71,bottom=.19,wspace=.10)
dark='#152f46'
fig.text(.035,.91,'Does the effect travel from medicine to news?',size=18,weight='bold',color=dark)
fig.text(.035,.83,'Change in next-batch loss when swapping competing tokens instead of confidence, at equal total KL.',size=11)
for j,a in enumerate(ax):
 a.axvline(0,c='#627181',lw=1)
 for i in range(2):
  for k in range(2):
   x=v[j,i,:,:,:,1+2*k].mean((1,2))
   y=3-2*i-k
   color=['#07766c','#be5422'][k]
   a.scatter(x,y+np.linspace(-.15,.15,9),s=20,c=color,alpha=.44,lw=0)
   a.scatter(x.mean(),y,marker='D',s=70,c=color,edgecolor='white',zorder=4)
 a.set_yticks([3,2,1,0],['Dot · per token','Dot · batch','Radial · per token','Radial · batch'])
 a.set_ylim(-.5,3.5);a.spines[:].set_visible(False);a.grid(axis='y',alpha=.18)
 a.set_title(['PubMed','CNN/DailyMail'][j],loc='left',weight='bold',size=13,color=dark)
 a.tick_params(length=0,pad=5);a.locator_params(axis='x',nbins=5)
fig.text(.035,.04,'Millinats per predicted token   /   Full feasible budget   /   Each dot is a training start. Diamonds show means.',size=10)
fig.savefig('positions.png',dpi=170)
g=z['geometry']
linear=(g[...,1,0]-g[...,0,0]).mean((2,3))*1000
actual=v[1,:,:,:,:,1].mean((2,3))
sham=(g[...,1,2]-g[...,0,2]).mean((2,3))*1000
fig,axs=plt.subplots(1,2,figsize=(10,4.7),sharey=True)
fig.subplots_adjust(left=.08,right=.96,top=.72,bottom=.22,wspace=.14)
fig.text(.04,.91,'A small remainder can reverse the sign',fontsize=17,weight='bold',color=dark)
fig.text(.04,.83,'News  /  Full per-token budget  /  Each line joins a local prediction to the observed change for one start.',fontsize=10)
for i,a in enumerate(axs):
 a.axhline(0,c='#546878',lw=1)
 a.set_title(['Dot attention','Radial attention'][i],loc='left',fontsize=12,weight='bold',color=dark)
 for j in range(9):
  color='#bf4820' if actual[i,j]<0 else '#087365'
  a.plot([j+1]*2,[linear[i,j],actual[i,j]],color=color,lw=2)
  a.scatter(j+1,linear[i,j],s=40,facecolor='white',edgecolor=color,zorder=3)
  a.scatter(j+1,actual[i,j],s=28,color=color,zorder=4)
  a.scatter(j+1,sham[i,j],s=22,marker='x',color='#5563ae',zorder=3)
 a.set_xticks(range(1,10));a.set_ylim(-.007,.056);a.spines[:].set_visible(False);a.tick_params(length=0,pad=5);a.grid(axis='y',alpha=.15)
fig.text(.045,.105,'Open circle   Local prediction         Filled circle   Observed         Cross   Randomized direction',fontsize=10)
fig.text(.045,.043,'Horizontal axis   Paired start (1–9)           Vertical axis   Loss difference in millinats per token',fontsize=9)
fig.savefig('directions.png',dpi=170)
