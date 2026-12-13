import numpy as np,matplotlib.pyplot as plt,csv
rows=list(csv.DictReader(open('invariant.csv')))
fig,axs=plt.subplots(1,2,figsize=(11,4.6))
ax,bx=axs
t=np.linspace(-3.6,-.4,321)
b=np.exp(1)/(1+np.exp(1))**2
for i,c in enumerate(['#076981','#b74a23']):
 ax.plot(t,.5*b*(t+1+2*i)**2,color=c,label='Query '+str(i+1))
ax.plot(t,b*(1+(t+2)**2),color='#262a41',lw=2.5,label='Sum')
ax.scatter([-2],[b],color='#262a41')
ax.annotate('Minimum ≈ 0.197',(-2,b),xytext=(0,17),textcoords='offset points',ha='center')
ax.set(xlabel='Shared temperature adjustment',ylabel='Weighted squared mismatch',ylim=(-.025,.71))
ax.set_title('Two queries want different adjustments',weight='bold',loc='left')
ax.legend(ncol=3,frameon=False,loc='upper center',fontsize=9)
for e,c in zip(['dot','radial'],['#076981','#b74a23']):
 y=np.array([float(r['fraction']) for r in rows if r['endpoint']==e and r['arm']=='P']).reshape(6,6)*100
 bx.plot(range(6),y,color=c,alpha=.14)
 bx.plot(range(6),y.mean(1),color=c,lw=2,marker='o',label=e.title()+' start')
 bx.annotate('%.1f%%'%y[-1].mean(),(5,y[-1].mean()),xytext=(8,0),textcoords='offset points',va='center',color=c)
bx.set(xticks=range(6),xticklabels=[0,32,64,128,256,512],ylim=(0,105),xlim=(-.15,6.1),xlabel='Training update (even spacing)',ylabel='Residual squared sensitivity (%)')
bx.set_title('How much can temperature miss?',weight='bold',loc='left')
bx.legend(loc='lower right',frameon=False)
for a in axs:
 a.spines[['top','right']].set_visible(False)
 a.grid(axis='y',alpha=.18)
fig.tight_layout()
fig.savefig('penalty-geometry.png',dpi=170)
