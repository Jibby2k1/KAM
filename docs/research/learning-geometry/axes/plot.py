import csv,numpy as np,matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
rows=list(csv.DictReader(open('metrics.csv')))
r=sorted(set(float(x['rho']) for x in rows))
def values(t,m,a):
    return np.array([[float(x[k]) for k in ['mean','lo','hi']] for x in rows if x['arm']==a and x['metric']==m and int(x['update'])==t]).T
fig=plt.figure(figsize=(12,8))
plt.rcParams.update({'font.size':10,'text.color':'#172b43','axes.edgecolor':'#a5b2bd','axes.spines.top':False,'axes.spines.right':False})
gs=fig.add_gridspec(2,2,left=.085,right=.97,top=.84,bottom=.13,wspace=.21,hspace=.55)
ax=fig.add_subplot(gs[0,:])
fig.text(.085,.943,'When does an input-only axis improve prediction?',size=20,weight='bold')
fig.text(.085,.903,'Gain over supervised training after 4× stretch, in millinats per prediction     •     Teal means lower loss with the positive prior',size=12)
v=np.array([values(t,'gain','positive') for t in (8,32,128,256)])
ax.imshow(np.arcsinh(v[:,0]/35),aspect='auto',vmin=-3,vmax=3,cmap=LinearSegmentedColormap.from_list('p',['#9c3929','#f5d0bb','#fafafa','#78c6c1','#006761']))
for i,(m,l,h) in enumerate(v):
    for j,y in enumerate(m):
        ax.text(j,i,f'{y:+.0f}\n±{h[j]-y:.0f}',ha='center',va='center',weight='bold',color='white' if abs(y)>210 else '#172b43')
ax.set_yticks(range(4),[256,1024,4096,8192])
ax.set_ylabel('Training examples')
axes=[fig.add_subplot(gs[1,i]) for i in range(2)]
for a in [ax,*axes]:
    a.set_xticks(range(9),[f'{x:g}' for x in r])
    a.get_xticklabels()[4].set_weight('bold')
    a.set_xlabel('Signed anisotropy ρ')
for a,m,title in zip(axes,['degrees','stretch'],['Final mean axis error (degrees)','Final excess loss (millinats, log scale)']):
    a.set_title(title,loc='left',weight='bold',pad=10)
    a.axvspan(3.75,4.25,color='#edf1f5')
    a.grid(axis='y',alpha=.23)
    for i,(name,c,label) in enumerate(zip(['positive','corrected','supervised','sham','true'],['#bd4d25','#007e78','#394797','#735e76','#282d33'],['Positive prior','Label-selected sign','Supervised','Random sham','True axis'])):
        y,l,h=values(256,m,name)
        a.errorbar(np.arange(9)+.055*(i-2),y,yerr=h-y,fmt='o',ms=5,capsize=2,color=c,label=label)
axes[1].set_yscale('log')
axes[0].set_yticks([0,10,22.5,35,45])
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.037),ncol=5,frameon=False)
fig.text(.5,.019,'1,024 paired streams  •  Pointwise ±1.96 SE  •  Columns show discrete laws  •  Zero gives uniform angles  •  Color uses an asinh scale',ha='center',size=10)
fig.savefig('phase.png',dpi=180)
