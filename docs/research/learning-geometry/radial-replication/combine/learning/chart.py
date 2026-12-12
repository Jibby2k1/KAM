import numpy as np,matplotlib.pyplot as plt
g=np.load('geometry.npy');z=np.load('aggregate.npz')['z']
x=[0,64,128,256,512,1024,1280,1536,1792,2048]
ink='#142c44';blue='#17648a';red='#bc5122'
fig,axes=plt.subplots(2,2,figsize=(13,8.8))
fig.subplots_adjust(left=.08,right=.972,top=.806,bottom=.165,wspace=.18,hspace=.3)
fig.text(.045,.916,'Which bit changes the answer?',weight='bold',fontsize=23,color=ink)
fig.text(.045,.856,'We change each value and measure how much the score follows it. The competitor shares only the last letter.',fontsize=12,color=ink)
for i in range(2):
 for j in range(2):
  ax=axes[i,j];m=g[i,:,j].mean(0)
  d=z[i,:,j,1,:,:,2].mean((0,2))
  for data,c,label,style in [(m[:,0],blue,'Requested bit','-'),(m[:,3],red,'Same-ending competitor','-'),(d,ink,'All 16 correct','--')]:
   ax.plot(x,data*100,lw=2.25,color=c,label=label,ls=style,marker='o',ms=4)
  ax.set_title(['Dot','Radial'][i]+['  ·  Raw characters','  ·  Pooled name'][j],weight='bold',color=ink)
  ax.set_ylim(-4,104);ax.grid(axis='y',alpha=.23);ax.spines[['top','right','left']].set_visible(False)
  ax.set_xticks([0,256,512,1024,1536,2048])
  if j==0:ax.set_ylabel('Percent')
  if i==1:ax.set_xlabel('Training updates')
fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,frameon=False,loc='lower center',bbox_to_anchor=(.5,.05))
fig.text(.043,.025,'Solid curves show shares of log-odds variance across assignments. The dashed curve is the fraction of complete questions passed. Means over 32 starts.',color=ink,fontsize=10)
fig.savefig('learning.png',dpi=160);fig.savefig('thumb.png',dpi=75)
