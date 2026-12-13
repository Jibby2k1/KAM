import csv,numpy as np,matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
data=list(csv.DictReader(open('by_start.csv')))
steps=[32,128,512,1024,1536,2048]
def values(arm,key):
 return np.array([[float(r[key]) for r in data if r['arm']==arm and int(r['end'])==j] for j in steps])
ink='#112e42';colors=['#006f63','#b44821']
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink})
fig,axs=plt.subplots(2,3,figsize=(13.4,7.9))
fig.subplots_adjust(left=.075,right=.98,top=.792,bottom=.17,hspace=.49,wspace=.245)
fig.text(.036,.925,'Do large turns survive when gradients combine?',weight='bold',size=20)
fig.text(.036,.868,'Two candidate gradients at each key, evaluated at the weights reached by each training rule. Thin lines follow individual starts.',size=11)
for ax,(k,label) in zip(axs.flat,[('turn','Keys turning over 45°'),('energy','Their share of squared length'),('mass_turn','Their share of attention'),('sign','Loss from opposite signs'),('residual','Remaining cosine loss'),('projected','Cosine loss at shared weights')]):
 ax.spines[:].set_visible(False)
 ax.grid(axis='y',alpha=.18)
 ax.tick_params(length=0,labelsize=9,pad=6)
 ax.set_xticks(range(6),steps)
 ax.set_title(label,loc='left',pad=8,size=12,weight='bold')
 for arm,c in zip('IR',colors):
  y=values(arm,k)
  ax.plot(y,color=c,alpha=.18,lw=.9)
  ax.plot(y.mean(1),color=c,lw=2.4,marker='o',ms=4)
 ax.set_ylim(bottom=0)
 if k in ['turn','energy','mass_turn']:ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
fig.legend([Line2D([],[],color=c,marker='o') for c in colors],['Full gradient','Reflected gradient'],ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.5,.06))
fig.text(.036,.026,'Each point covers updates since the previous label. The first begins at initialization. Bottom row uses 1 − cosine. The weight measurement precedes AdamW.',size=9.6)
fig.savefig('turns.png',dpi=155)
fig,axes=plt.subplots(1,3,figsize=(12.4,4.9))
fig.subplots_adjust(top=.73,left=.04,right=.96,bottom=.15)
fig.text(.04,.888,'Same sign flip, three different turns',weight='bold',size=19)
fig.text(.04,.80,'The horizontal component always goes from +1 to −1. Only the shared vertical component changes.',size=11)
for ax,angle in zip(axes,[60,90,120]):
 h=1/np.tan(np.deg2rad(angle/2))
 ax.set(aspect='equal',xlim=(-1.65,1.65),ylim=(-.16,2.25))
 ax.axis('off')
 ax.axhline(0,color='#bfcbd3')
 ax.axvline(0,color='#bfcbd3')
 ax.plot([-1,1],[h,h],ls='--',lw=1,color='#74878e')
 for i,c in zip([1,-1],colors):
  ax.annotate('',xy=(i,h),xytext=(0,0),arrowprops=dict(arrowstyle='-|>',lw=3,color=c,mutation_scale=17))
  ax.text(1.14*i,h,'x' if i==1 else 'y',color=c,weight='bold',size=14,ha='center')
 a=np.linspace(-angle/2,angle/2,90)*np.pi/180
 ax.plot(.36*np.sin(a),.36*np.cos(a),color=ink)
 ax.text(0,h+.22,str(angle)+'°',ha='center',size=17,weight='bold')
 ax.text(0,-.14,'cosine = '+{60:'0.5',90:'0',120:'−0.5'}[angle],ha='center',va='top',size=11)
fig.text(.04,.035,'Illustrative vectors in the plane spanned by a key and the shared perpendicular component. No dimensionality reduction is required.',size=9.5)
fig.savefig('sign.png',dpi=150)
