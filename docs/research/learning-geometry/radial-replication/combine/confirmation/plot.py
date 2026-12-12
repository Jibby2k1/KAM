import numpy as np
import matplotlib.pyplot as plt
f=np.load('aggregate.npz')
z=f['held'][:,:,:,1,-1,:,2].mean(-1)*100
fig,axes=plt.subplots(1,3,figsize=(13.5,5.9))
fig.subplots_adjust(left=.066,right=.98,top=.715,bottom=.25,wspace=.29)
ink='#152c44'; blue='#17668b';red='#ba5022'
fig.text(.038,.885,'Does the result hold across new training runs?',color=ink,fontsize=21,weight='bold')
fig.text(.038,.807,'Each line connects the same starting weights. The right panel isolates the attention rule after pooling the letters.',color=ink,fontsize=12)
for i,a in enumerate(axes):
 v=z[i] if i<2 else z[:,:,1].T
 c=[blue,red,'#13736d'][i]
 for u in v:a.plot([0,1],u,color=c,alpha=.22,lw=1,marker='o',ms=3)
 for k,h in enumerate(v.mean(0)):
  a.scatter(k,h,color=ink,s=60,zorder=5,edgecolor='white')
  a.text(k+.07*(1 if k else -1),h,f'{h:.1f}%',weight='bold',ha='left' if k else 'right',va='center',color=ink)
 a.set_xlim(-.52,1.52)
 a.set_xticks([0,1],['Raw','Pooled'] if i<2 else ['Dot','Radial'])
 a.spines[['top','right','left']].set_visible(False)
 a.grid(axis='y',alpha=.22)
 a.set_title(['Dot attention','Radial attention','Pooled comparison'][i],weight='bold',color=ink)
 a.set_ylim((-3,104) if i<2 else (min(90,v.min()-1),100.5))
axes[0].set_ylabel('Paired queries passed (%)')
fig.text(.038,.107,'Each dot on a line is one start. Dark points mark means. The right axis is expanded.',color=ink,fontsize=11)
fig.text(.038,.048,'32 paired starts  /  64 new held families  /  1,024 questions per start  /  Each pass requires 16 correct assignments',color=ink,fontsize=10)
fig.savefig('confirm.png',dpi=165);fig.savefig('thumb.png',dpi=75)
