import numpy as np,csv,matplotlib.pyplot as plt
r=list(csv.DictReader(open('tests.csv')))
fig,axes=plt.subplots(1,2,figsize=(11,5.5),sharex=True,sharey=True,layout='constrained')
for ax,k,label in zip(axes,'SD',['Spline head','Additive head']):
 t=[v for v in r if v['kind']==k]
 mu,lo,hi,pred,old=np.array([[float(v[z]) for z in ['actual','lo','hi','predicted','constant']] for v in t]).T
 y=np.arange(len(t))[::-1]
 ax.axvline(0,color='#7d8794',lw=.9)
 ax.errorbar(mu,y,xerr=[mu-lo,hi-mu],fmt='o',color='#123b5e',ms=6,capsize=3,lw=1.6,label='Measured')
 ax.scatter(pred,y+.19,marker='D',s=30,color='#018173',label='From surprise frequencies')
 ax.scatter(old,y-.19,marker='x',lw=2,s=42,color='#c45227',label='From old averages')
 ax.set_ylim(-.55,4.55)
 ax.set_yticks(y,['Reuters → Reuters','Reuters → ICML','Reuters → R Journal','BillSum → ICML','BillSum → R Journal'])
 ax.set_title(label,weight='bold')
 ax.axhspan(3.5,4.5,color='#f6eee4',zorder=-3)
 ax.spines[['right','top','left']].set_visible(False);ax.tick_params(axis='y',length=0)
 ax.grid(axis='x',alpha=.15)
ax=axes[0]
h,l=ax.get_legend_handles_labels()
fig.legend(h,l,ncol=3,frameon=False,loc='outside lower center')
fig.suptitle('Could we predict the effect of giving surprises extra weight?',fontsize=15,weight='bold')
for ax in axes:ax.set_xlabel("Saving over ordinary training (millinats per target)",fontsize=10)
fig.savefig('forecast.png',dpi=170)
